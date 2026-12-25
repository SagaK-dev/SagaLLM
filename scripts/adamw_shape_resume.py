"""Opt-in synthetic CPU restart and narrower-overhead AdamW experiment.

Uses only freshly initialized weights and generated tokens. No program input
checkpoint/corpus, production optimizer changes, or training admission.
Run with the same restricted CPU environment as scripts.adamw_resume.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
from time import perf_counter_ns

import torch

from sagallm.curriculum_response_accumulation import backward_response_group
from sagallm.curriculum_runtime import environment, model_snapshot, optimizer_state_pin
from sagallm.exposure_trace import canonical, require
from sagallm.model import SagaTransformer
from sagallm.training import checkpoint_save, restore_checkpoint
from scripts.adamw_resume import compare, configure_cpu, isolated, state_pins, update
from scripts.audit_curriculum_first_update import cpu_record, gradient_pin
from scripts.audit_curriculum_integrated_rehearsal import SEEDS
from scripts.audit_curriculum_production_shape import CFG, LR, row

PROFILES = ("fp32", "fp64_sqrt", "fp64_sqrt_direct")
POOL = 8
MAX_STEPS = 256
MAX_DIRECT_STEPS = 2048  # Bound shared experimental direct step; shape schedule stays 256.
DEFAULT_STEPS = 32
DEFAULT_SPLIT = 17
WARMUP = 4
MEASURED = 24
SCOPE = "synthetic-adamw-shape-v1"


@torch.no_grad()
def direct_step(opt, step):
    """Experimental fixed single-tensor CPU AdamW, without TorchFunctionMode.

    Keep the existing FP32 moments and widen only sqrt. Use standard AdamW
    state so the existing checkpoint writer and reader can test restart.
    This deliberately does not support general optimizer configurations.
    """
    require(type(opt) is torch.optim.AdamW and len(opt.param_groups) == 1
            and torch.get_default_dtype() == torch.float32
            and type(step) is int and 1 <= step <= MAX_DIRECT_STEPS,
            "Unsupported direct AdamW profile")
    group = opt.param_groups[0]
    expected = {"lr": LR, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01,
                **{k: False for k in ("amsgrad", "maximize", "foreach", "fused", "capturable",
                                      "differentiable")}}
    if "decoupled_weight_decay" in group:
        expected["decoupled_weight_decay"] = True
    require(set(group) == set(expected) | {"params"} and
            all(type(group[k]) is type(v) and group[k] == v for k, v in expected.items()),
            "Unsupported direct AdamW options")
    params = group["params"]
    require(params and (not opt.state if step == 1 else set(opt.state) == set(params)),
            "Unexpected direct AdamW state")
    # Preflight every parameter before mutating the first one.
    for p in params:
        g = p.grad
        require(p.device.type == "cpu" and p.dtype == torch.float32 and p.layout == torch.strided
                and g is not None and g.shape == p.shape and g.device.type == "cpu"
                and g.dtype == torch.float32 and g.layout == torch.strided,
                "Unsupported direct AdamW tensor")
        if step > 1:
            state = opt.state[p]
            require(set(state) == {"step", "exp_avg", "exp_avg_sq"}
                    and state["step"].dtype == torch.float32
                    and state["step"].device.type == "cpu" and state["step"].shape == ()
                    and state["step"].item() == step - 1
                    and all(state[k].dtype == torch.float32 and state[k].device.type == "cpu"
                            and state[k].shape == p.shape and state[k].layout == torch.strided
                            for k in ("exp_avg", "exp_avg_sq")), "Direct AdamW cursor/state drift")
    beta1, beta2 = expected["betas"]
    # Float step matches the non-capturable reference scalar.
    step_size = LR / (1 - beta1 ** float(step))
    correction2 = (1 - beta2 ** float(step)) ** 0.5
    for p in params:
        state = opt.state[p]
        if step == 1:
            state.update(step=torch.tensor(0.0, dtype=torch.float32, device="cpu"),
                         exp_avg=torch.zeros_like(p, memory_format=torch.preserve_format),
                         exp_avg_sq=torch.zeros_like(p, memory_format=torch.preserve_format))
        state["step"].add_(1)
        p.mul_(1 - LR * expected["weight_decay"])
        m, v = state["exp_avg"], state["exp_avg_sq"]
        m.lerp_(p.grad, 1 - beta1)
        v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
        denom = (v.double().sqrt().float() / correction2).add_(expected["eps"])
        p.addcdiv_(m, denom, value=-step_size)


def shape_trial(seed):
    require(seed in SEEDS, "Unknown synthetic seed")
    torch.manual_seed(71)
    model = SagaTransformer(CFG)
    require(CFG.parameter_count() == 1722048, "Production shape changed")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, foreach=False, fused=False)
    groups = [[row(f"shape-resume-{seed}", i, j, 64)[0] for j in range(4)] for i in range(POOL)]
    torch.manual_seed(seed)
    return model, opt, groups


def shape_update(model, opt, profile, step):
    if profile == "fp64_sqrt_direct":
        direct_step(opt, step)
    else:
        require(profile in PROFILES, "Unknown shape arithmetic profile")
        update(model, opt, profile)


def segment(seed, profile, start, stop, *, source=None, save=None):
    require(profile in PROFILES and 0 <= start < stop <= MAX_STEPS
            and (start == 0) == (source is None), "Invalid synthetic shape segment")
    model, opt, groups = shape_trial(seed)
    identity = {"scope": SCOPE, "seed": seed, "profile": profile, "pool": POOL,
                "batch": 4, "length": 64}
    if source is not None:
        state = torch.load(source, map_location="cpu", weights_only=True)
        require(state["train_state"] == identity and state["step"] == start,
                "Checkpoint seed, profile or cursor changed")
        restore_checkpoint(state, model, opt)
        torch.set_rng_state(state["cpu_rng_state"])
    initial = state_pins(model, opt, start)
    entries = []
    for i in range(start, stop):
        index = i if i < POOL else torch.randint(POOL, ()).item()
        rows = groups[index]
        opt.zero_grad(set_to_none=True)
        result = backward_response_group(model, rows, expected_tokens=sum(r["response_tokens"] for r in rows))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        gradient = gradient_pin(model)
        shape_update(model, opt, profile, i + 1)
        entries.append(canonical({"step": i + 1, "group": index, "loss": result["response_loss"],
                                  "gradient": gradient, "weights": model_snapshot(model)["state_sha256"],
                                  "moments": optimizer_state_pin(model, opt, i + 1)}) + b"\n")
    if save is not None:
        checkpoint_save(save, model, opt, stop, model.config, identity)
    return initial, b"".join(entries), state_pins(model, opt, stop)


def phase(start, stop, final, seeds, folder):
    result = {}
    for profile in PROFILES:
        for seed in seeds:
            name = f"{profile}-{seed}"
            path = folder / (name + ".pt")
            result[name] = segment(seed, profile, start, stop, source=path if start else None,
                                   save=path if stop < final else None)
    return result


def compare_wide(full, seeds):
    for seed in seeds:
        require(full[f"fp64_sqrt-{seed}"] == full[f"fp64_sqrt_direct-{seed}"],
                "Direct wide arithmetic differs from observed wide reference")


def measure(profile):
    import resource

    model, opt, _ = shape_trial(SEEDS[0])
    elapsed, optimizer = [], []
    for i in range(WARMUP + MEASURED):
        rows = [row("cost", i, j, 64)[0] for j in range(4)]
        start = perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        backward_response_group(model, rows, expected_tokens=sum(r["response_tokens"] for r in rows))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        before = perf_counter_ns()
        shape_update(model, opt, profile, i + 1)
        end = perf_counter_ns()
        if i >= WARMUP:
            elapsed.append(end - start)
            optimizer.append(end - before)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"profile": profile, "step_ns": elapsed, "optimizer_ns": optimizer,
            "peak_rss_kib": peak, **state_pins(model, opt, WARMUP + MEASURED)}


def benchmark():
    trials = [isolated(measure, profile) for i in range(len(PROFILES))
              for profile in PROFILES[i:] + PROFILES[:i]]
    summary = {}
    for profile in PROFILES:
        rows = [r for r in trials if r["profile"] == profile]
        require(len({(r["weights"], r["moments"], r["rng"]) for r in rows}) == 1,
                "Timing trial state drift")
        summary[profile] = {"step_ms": statistics.median(statistics.median(r["step_ns"]) for r in rows) / 1e6,
                            "optimizer_ms": statistics.median(statistics.median(r["optimizer_ns"]) for r in rows) / 1e6,
                            "peak_mib": statistics.median(r["peak_rss_kib"] for r in rows) / 1024}
    require(all(trials[1][k] == trials[2][k] for k in ("weights", "moments", "rng")),
            "Direct wide timing trial differs from reference")
    return {"warmup": WARMUP, "measured": MEASURED, "summary": summary, "trials": trials}


def run(output, steps, split, seeds, *, timing=False):
    require(POOL < split < steps <= MAX_STEPS and seeds and len(set(seeds)) == len(seeds)
            and all(seed in SEEDS for seed in seeds), "Invalid synthetic shape schedule")
    output.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        full = isolated(phase, 0, steps, steps, seeds, folder)
        prefix = isolated(phase, 0, split, steps, seeds, folder)
        tail = isolated(phase, split, steps, steps, seeds, folder)
        results = {name: compare(original, prefix[name], tail[name]) for name, original in full.items()}
        compare_wide(full, seeds)
    for name, original in full.items():
        (output / (name + ".jsonl")).write_bytes(original[1])
    report = {"schema": SCOPE, "scope": "SYNTHETIC_ONLY", "training_admission": "NOT_AUTHORIZED",
              "real_training": False, "independent_benchmark": "NOT_RUN",
              "cross_host_parity": "NOT_ESTABLISHED", "hardware": cpu_record(),
              "runtime": environment(), "MKL_CBWR": os.environ["MKL_CBWR"],
              "parameter_count": CFG.parameter_count(), "config": CFG.to_dict(),
              "steps": steps, "split": split, "seeds": seeds, "pool": POOL, "batch": 4, "length": 64,
              "results": results, "wide_direct_exact": True,
              "timing": benchmark() if timing else "NOT_RUN"}
    with (output / "shape-resume.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--split", type=int, default=DEFAULT_SPLIT)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    configure_cpu()
    run(args.output, args.steps, args.split, tuple(args.seed or SEEDS), timing=args.benchmark)


if __name__ == "__main__":
    main()
