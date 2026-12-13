"""Linux synthetic CPU timing in fresh processes. Use the adamw_resume environment."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import torch

from sagallm.curriculum_response_accumulation import backward_response_group
from sagallm.curriculum_runtime import environment, model_snapshot, optimizer_state_pin
from sagallm.exposure_trace import require
from sagallm.model import SagaTransformer
from scripts.adamw_resume import configure_cpu, isolated, update
from scripts.audit_curriculum_first_update import cpu_record
from scripts.audit_curriculum_production_shape import CFG, LR, row

MODES = ("fp32", "observed_fp32", "fp64_sqrt")
WARMUP = 4
MEASURED = 24


def measure(profile):
    import resource

    torch.manual_seed(71)
    model = SagaTransformer(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, foreach=False, fused=False)
    elapsed, optimizer = [], []
    for i in range(WARMUP + MEASURED):
        rows = [row("cost", i, j, 64)[0] for j in range(4)]
        tokens = sum(r["response_tokens"] for r in rows)
        start = perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        backward_response_group(model, rows, expected_tokens=tokens)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        before = perf_counter_ns()
        update(model, opt, profile)
        end = perf_counter_ns()
        if i >= WARMUP:
            elapsed.append(end - start)
            optimizer.append(end - before)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"profile": profile, "step_ns": elapsed, "optimizer_ns": optimizer,
            "peak_rss_kib": peak, "weights": model_snapshot(model)["state_sha256"],
            "moments": optimizer_state_pin(model, opt, WARMUP + MEASURED)}


def run():
    results = []
    for i in range(len(MODES)):
        for profile in MODES[i:] + MODES[:i]:
            results.append(isolated(measure, profile))
    summary = {}
    for profile in MODES:
        rows = [r for r in results if r["profile"] == profile]
        require(len({(r["weights"], r["moments"]) for r in rows}) == 1, "Repeat drift")
        summary[profile] = {
            "step_ms": statistics.median(statistics.median(r["step_ns"]) for r in rows) / 1e6,
            "optimizer_ms": statistics.median(statistics.median(r["optimizer_ns"]) for r in rows) / 1e6,
            "peak_mib": statistics.median(r["peak_rss_kib"] for r in rows) / 1024,
        }
    require(all(results[0][k] == results[1][k] for k in ("weights", "moments")),
            "Observer changed FP32 result")
    return {"scope": "SYNTHETIC_ONLY", "training_admission": "NOT_AUTHORIZED",
            "runtime": environment(), "hardware": cpu_record(), "config": CFG.to_dict(),
            "warmup": WARMUP, "measured": MEASURED, "batch": 4, "length": 64,
            "summary": summary, "trials": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    configure_cpu()
    report = run()
    with args.output.open("x", encoding="utf8") as handle:
        json.dump(report, handle, indent=2)
    print(report["summary"])
