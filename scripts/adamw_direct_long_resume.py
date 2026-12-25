"""Compare direct wide AdamW at 2,048 synthetic updates to pinned #151 traces.

The two reference runs reported Intel and AMD. This experiment compares a
newly executed direct path to their archived observed-wide results; it does
not mean the direct path ran on those historical processors. No external
checkpoint, corpus, real training, or production integration is accepted.
"""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import tempfile
import zipfile

STEPS = 2048
SPLIT = 1023
SEEDS = (17, 29, 43)
PROFILES = ("fp32", "fp64_sqrt")
REFERENCES = {
    "intel": {"artifact": 16649157556, "vendor": "GenuineIntel", "size": 1560437,
              "sha256": "4a003790f95a6aab93a2e4f2127c66e73ee7bb3d3451d5b729f0baced7f69c1b"},
    "amd": {"artifact": 16649506886, "vendor": "AuthenticAMD", "size": 1560372,
            "sha256": "f52ad906a4386b064d39e39e1752bc7654e223eb1ab0eccb2d5a64ce51f84fbd"},
}
RUN = 49050301855
HEAD = "819b7b05651b564d210ce097a701d36efdd1cbb0"
WIDE_SHA = "946a83485de3bf8a112c4e3c761b083223e28b51b12571eaa35131ee2da98bdb"
FIELDS = {"step", "group", "loss", "gradient", "weights", "moments"}
NAMES = {f"{p}-{s}" for p in PROFILES for s in SEEDS}
MEMBERS = {"cost.json", "resume.json", *(n + ".jsonl" for n in NAMES)}
SCOPE = "synthetic-adamw-direct-long-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha(v):
    return isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) is not None


def validate_trace(raw, receipt):
    require(set(receipt) == {"continuous_sha256", "resumed_sha256", "boundary", "restored", "final"}
            and receipt["continuous_sha256"] == receipt["resumed_sha256"] == digest(raw),
            "Long trace hash drift")
    require(receipt["boundary"] == receipt["restored"]
            and all(set(receipt[p]) == {"weights", "moments", "rng"}
                    and all(sha(v) for v in receipt[p].values()) for p in ("boundary", "restored", "final")),
            "Long restart pins drift")
    lines = raw.splitlines(keepends=True)
    require(len(lines) == STEPS, "Long trace length drift")
    rows = []
    for i, line in enumerate(lines, 1):
        row = json.loads(line)
        require(set(row) == FIELDS and canonical(row) + b"\n" == line
                and type(row["step"]) is int and row["step"] == i
                and type(row["group"]) is int and 0 <= row["group"] < 64
                and (i > 64 or row["group"] == i - 1)
                and type(row["loss"]) is float and math.isfinite(row["loss"])
                and all(sha(row[k]) for k in ("gradient", "weights", "moments")), "Invalid long trace")
        rows.append(row)
    require(all(receipt["boundary"][k] == rows[SPLIT-1][k] and receipt["final"][k] == rows[-1][k]
                for k in ("weights", "moments")), "Long boundary/final receipt drift")


def read_reference(path, spec):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == spec["size"],
            "Pinned reference size drift")
    with path.open("rb") as handle:
        raw = handle.read(spec["size"] + 1)
    require(len(raw) == spec["size"] and digest(raw) == spec["sha256"], "Pinned reference SHA-256 drift")
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(len(z.namelist()) == len(MEMBERS) and set(z.namelist()) == MEMBERS,
                "Reference archive member drift")
        data = {}
        for name in MEMBERS:
            item = z.getinfo(name)
            require(not item.is_dir() and not item.flag_bits & 1 and 0 < item.file_size <= 1024 * 1024,
                    "Reference member bounds")
            data[name] = z.read(item)
    report = json.loads(data["resume.json"])
    runtime = report["runtime"]
    require(report["scope"] == "SYNTHETIC_ONLY" and report["training_admission"] == "NOT_AUTHORIZED"
            and report["steps"] == STEPS and report["split"] == SPLIT and report["MKL_CBWR"] == "COMPATIBLE"
            and report["hardware"]["cpu"]["vendor_id"] == spec["vendor"]
            and report["hardware"]["cpu_capability"] == "AVX2"
            and runtime["python"] == "3.11.18" and runtime["torch"] == "2.15.0+cpu"
            and runtime["torch_threads"] == runtime["torch_interop_threads"] == 1
            and runtime["mkldnn_enabled"] is False and runtime["deterministic_algorithms"] is True
            and runtime["deterministic_warn_only"] is False
            and runtime["pythonhashseed"] == "0" and set(report["results"]) == NAMES,
            "Reference scope/profile drift")
    for name in NAMES:
        validate_trace(data[name + ".jsonl"], report["results"][name])
    return report, {name: data[name + ".jsonl"] for name in NAMES}


def reference_pair(intel, amd):
    refs = {"intel": read_reference(intel, REFERENCES["intel"]), "amd": read_reference(amd, REFERENCES["amd"])}
    a, b = refs["intel"], refs["amd"]
    for seed in SEEDS:
        name = f"fp64_sqrt-{seed}"
        require(a[1][name] == b[1][name] and a[0]["results"][name] == b[0]["results"][name],
                "Archived wide pair diverges")
    require(digest(b"".join(a[1][f"fp64_sqrt-{s}"] for s in SEEDS)) == WIDE_SHA,
            "Archived concatenated wide trace drift")
    return refs


def segment(seed, start, stop, *, source=None, save=None):
    import torch
    from sagallm.curriculum_response_accumulation import backward_response_group
    from sagallm.curriculum_runtime import model_snapshot, optimizer_state_pin
    from sagallm.training import checkpoint_save, restore_checkpoint
    from scripts.adamw_resume import state_pins
    from scripts.adamw_shape_resume import direct_step
    from scripts.audit_curriculum_first_update import gradient_pin, make_trial

    require(seed in SEEDS and 0 <= start < stop <= STEPS and (start == 0) == (source is None),
            "Invalid direct long segment")
    model, opt, groups = make_trial(seed)
    require(len(groups) == 64 and model.config.parameter_count() == 2864, "Tiny fixture drift")
    identity = {"scope": SCOPE, "seed": seed, "profile": "fp64_sqrt_direct"}
    if source is not None:
        state = torch.load(source, map_location="cpu", weights_only=True)
        require(state["train_state"] == identity and state["step"] == start, "Direct checkpoint identity drift")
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
        direct_step(opt, i + 1)
        entries.append(canonical({"step": i + 1, "group": index, "loss": result["response_loss"],
                                  "gradient": gradient, "weights": model_snapshot(model)["state_sha256"],
                                  "moments": optimizer_state_pin(model, opt, i + 1)}) + b"\n")
    if save is not None:
        checkpoint_save(save, model, opt, stop, model.config, identity)
    return initial, b"".join(entries), state_pins(model, opt, stop)


def phase(start, stop, folder):
    return {seed: segment(seed, start, stop, source=folder / f"{seed}.pt" if start else None,
                          save=folder / f"{seed}.pt" if stop < STEPS else None) for seed in SEEDS}


def run(intel, amd, output):
    from sagallm.curriculum_runtime import environment
    from scripts.adamw_resume import compare, isolated
    from scripts.audit_curriculum_first_update import cpu_record

    refs = reference_pair(intel, amd)
    output.mkdir()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        full = isolated(phase, 0, STEPS, folder)
        prefix = isolated(phase, 0, SPLIT, folder)
        tail = isolated(phase, SPLIT, STEPS, folder)
        results = {seed: compare(full[seed], prefix[seed], tail[seed]) for seed in SEEDS}
    matches = {}
    for seed in SEEDS:
        raw = full[seed][1]
        validate_trace(raw, results[seed])
        (output / f"fp64_sqrt_direct-{seed}.jsonl").write_bytes(raw)
        name = f"fp64_sqrt-{seed}"
        matches[str(seed)] = {vendor: raw == data[name] and results[seed] == report["results"][name]
                              for vendor, (report, data) in refs.items()}
    exact = all(all(v.values()) for v in matches.values())
    report = {"schema": SCOPE, "scope": "SYNTHETIC_ONLY", "training_admission": "NOT_AUTHORIZED",
              "real_training": False, "independent_benchmark": "NOT_RUN",
              "direct_cross_vendor_execution": "NOT_ESTABLISHED",
              "historical_reference_run": RUN, "historical_reference_head": HEAD,
              "reference_artifacts": REFERENCES, "hardware": cpu_record(), "runtime": environment(),
              "steps": STEPS, "split": SPLIT, "parameter_count": 2864, "seeds": SEEDS,
              "results": results, "reference_matches": matches,
              "status": "EXACT_REFERENCE_MATCH" if exact else "DRIFT_DETECTED",
              "combined_trace_sha256": digest(b"".join(full[s][1] for s in SEEDS))}
    with (output / "direct-long.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["status"])
    if not exact:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--intel", required=True, type=Path)
    p.add_argument("--amd", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    from scripts.adamw_resume import configure_cpu
    configure_cpu()
    run(args.intel, args.amd, args.output)


if __name__ == "__main__":
    main()
