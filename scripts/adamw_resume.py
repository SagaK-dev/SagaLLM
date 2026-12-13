"""Long, synthetic CPU replay. No external checkpoint or corpus input.

ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE PYTHONPATH=src \
    python -m scripts.adamw_resume --output resume-study

The first 64 groups match diagnose_adamw. Further updates sample that pool
with replacement from the CPU RNG saved by the standard checkpoint writer.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

import torch

from sagallm.curriculum_response_accumulation import backward_response_group
from sagallm.curriculum_runtime import environment, model_snapshot, optimizer_state_pin
from sagallm.exposure_trace import canonical, digest, require
from sagallm.training import checkpoint_save, restore_checkpoint
from scripts.audit_curriculum_first_update import cpu_record, gradient_pin, make_trial
from scripts.audit_curriculum_integrated_rehearsal import SEEDS
from scripts.diagnose_adamw import AdamWStep

STEPS = 2048
SPLIT = 1023
PROFILES = ("fp32", "fp64_sqrt")


def configure_cpu():
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mkldnn.enabled = False
    require(torch.backends.cpu.get_cpu_capability() == "AVX2" and torch.backends.mkl.is_available()
            and os.environ.get("MKL_CBWR") == "COMPATIBLE", "Expected restricted CPU profile")


def isolated(fn, *args):
    """Use a new interpreter for each phase, including the restart."""
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                             initializer=configure_cpu) as pool:
        return pool.submit(fn, *args).result()


def update(model, opt, profile):
    if profile == "fp32":
        opt.step()
        return
    require(profile in ("observed_fp32", "fp64_sqrt"), "Unknown arithmetic profile")
    with AdamWStep(wide=profile == "fp64_sqrt", capture=False) as probe:
        opt.step()
    probe.check(model, opt)


def state_pins(model, opt, step):
    return {"weights": model_snapshot(model)["state_sha256"],
            "moments": optimizer_state_pin(model, opt, step),
            "rng": digest(bytes(torch.get_rng_state().tolist()))}


def segment(seed, profile, start, stop, *, source=None, save=None):
    require(profile in PROFILES and 0 <= start < stop <= STEPS, "Invalid synthetic segment")
    require((start == 0) == (source is None), "Restart requires the matching checkpoint")
    model, opt, groups = make_trial(seed)
    identity = {"scope": "synthetic-adamw-v1", "seed": seed, "profile": profile}
    if source is not None:
        # Only the temporary file produced in this run is accepted by the CLI.
        state = torch.load(source, map_location="cpu", weights_only=True)
        require(state["train_state"] == identity and state["step"] == start,
                "Checkpoint seed, arithmetic profile or position changed")
        restore_checkpoint(state, model, opt)
        torch.set_rng_state(state["cpu_rng_state"])
    initial = state_pins(model, opt, start)
    entries = []
    for i in range(start, stop):
        index = i if i < len(groups) else torch.randint(len(groups), ()).item()
        rows = groups[index]
        opt.zero_grad(set_to_none=True)
        result = backward_response_group(model, rows, expected_tokens=sum(r["response_tokens"] for r in rows))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        gradient = gradient_pin(model)
        update(model, opt, profile)
        entries.append(canonical({
            "step": i + 1, "group": index, "loss": result["response_loss"], "gradient": gradient,
            "weights": model_snapshot(model)["state_sha256"],
            "moments": optimizer_state_pin(model, opt, i + 1),
        }) + b"\n")
    if save is not None:
        checkpoint_save(save, model, opt, stop, model.config, identity)
    return initial, b"".join(entries), state_pins(model, opt, stop)


def phase(start, stop, folder):
    results = {}
    for profile in PROFILES:
        for seed in SEEDS:
            name = f"{profile}-{seed}"
            path = folder / (name + ".pt")
            results[name] = segment(seed, profile, start, stop,
                                    source=path if start else None,
                                    save=path if stop < STEPS else None)
    return results


def compare(full, prefix, tail):
    require(full[0] == prefix[0] and prefix[2] == tail[0] and full[2] == tail[2],
            "Model, optimizer or RNG changed across checkpoint boundary")
    joined = prefix[1] + tail[1]
    require(full[1] == joined, "Resumed update sequence differs")
    return {"continuous_sha256": digest(full[1]), "resumed_sha256": digest(joined),
            "boundary": prefix[2], "restored": tail[0], "final": full[2]}


def run(output):
    output.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        full = isolated(phase, 0, STEPS, folder)
        prefix = isolated(phase, 0, SPLIT, folder)
        tail = isolated(phase, SPLIT, STEPS, folder)
        results = {}
        for name, original in full.items():
            results[name] = compare(original, prefix[name], tail[name])
            (output / (name + ".jsonl")).write_bytes(original[1])
    report = {"scope": "SYNTHETIC_ONLY", "training_admission": "NOT_AUTHORIZED",
              "hardware": cpu_record(), "runtime": environment(), "MKL_CBWR": os.environ["MKL_CBWR"],
              "steps": STEPS, "split": SPLIT, "results": results}
    (output / "resume.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_cpu()
    run(args.output)
