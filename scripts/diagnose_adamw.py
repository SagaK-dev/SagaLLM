"""Compare two sqrt paths inside AdamW on the fixed synthetic CPU fixture.

ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE PYTHONPATH=src \
    python -m scripts.diagnose_adamw --output observations.json

Compare fp32 to the corresponding uninstrumented one-off rehearsal first.
Then compare first_step by parameter and updates by seed on the two hosts.
Only the trial named fp64_sqrt widens the square root before rounding to FP32.
"""
import argparse
import hashlib
import os
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

from sagallm.curriculum_response_accumulation import backward_response_group
from sagallm.curriculum_runtime import _hash_fp32, environment, model_snapshot, optimizer_state_pin
from sagallm.exposure_trace import canonical, require
from scripts.audit_curriculum_first_update import cpu_record, gradient_pin, make_trial
from scripts.audit_curriculum_integrated_rehearsal import SEEDS
from scripts.audit_curriculum_pilot_design import serialized


def tensor_pin(tensor):
    require(tensor.dtype == torch.float32 and torch.isfinite(tensor).all().item(),
            "Expected finite FP32 tensor")
    h = hashlib.sha256()
    _hash_fp32(h, canonical(list(tensor.shape)), tensor)
    return h.hexdigest()


class AdamWStep(TorchFunctionMode):
    """Observe actual single-tensor AdamW operations only during optimizer.step()."""

    def __init__(self, *, wide, capture):
        self.wide = wide
        self.capture = capture
        self.decay = {}
        self.roots = {}
        self.denominators = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.sqrt:
            value = args[0]
            require(value.dtype == torch.float32, "Expected FP32 AdamW second moment")
            root = value.double().sqrt().float() if self.wide else func(*args, **(kwargs or {}))
            require(id(value) not in self.roots, "Repeated AdamW square root")
            self.roots[id(value)] = tensor_pin(root) if self.capture else None
            return root

        result = func(*args, **(kwargs or {}))
        if self.capture:
            if func is torch.Tensor.mul_ and isinstance(args[0], torch.nn.Parameter):
                self.decay[id(args[0])] = tensor_pin(result)
            elif func is torch.Tensor.addcdiv_:
                self.denominators[id(args[0])] = tensor_pin(args[2])
        return result

    def check(self, model, optimizer):
        states = optimizer.state
        require(self.roots.keys() == {id(states[p]["exp_avg_sq"]) for p in model.parameters()},
                "Unexpected AdamW square root inputs")
        if not self.capture:
            return None
        ids = {id(p) for p in model.parameters()}
        require(self.decay.keys() == self.denominators.keys() == ids,
                "Missing AdamW parameter operation")
        return {name: {
            "decayed": self.decay[id(p)],
            "exp_avg": tensor_pin(states[p]["exp_avg"]),
            "exp_avg_sq": tensor_pin(states[p]["exp_avg_sq"]),
            "sqrt": self.roots[id(states[p]["exp_avg_sq"])],
            "denominator": self.denominators[id(p)],
            "updated": tensor_pin(p),
        } for name, p in model.named_parameters()}


def replay(seed, *, wide):
    model, opt, groups = make_trial(seed)
    report = {"seed": seed, "initial": model_snapshot(model)["state_sha256"], "updates": []}
    for i, rows in enumerate(groups, 1):
        opt.zero_grad(set_to_none=True)
        backward_response_group(model, rows, expected_tokens=sum(r["response_tokens"] for r in rows))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        gradient = gradient_pin(model)
        with AdamWStep(wide=wide, capture=i == 1) as probe:
            opt.step()
        stages = probe.check(model, opt)
        if i == 1:
            report["first_step"] = stages
        report["updates"].append({
            "gradient": gradient,
            "moments": optimizer_state_pin(model, opt, i),
            "weights": model_snapshot(model)["state_sha256"],
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mkldnn.enabled = False
    require(torch.backends.cpu.get_cpu_capability() == "AVX2" and torch.backends.mkl.is_available()
            and os.environ.get("MKL_CBWR") == "COMPATIBLE", "Expected restricted CPU profile")
    report = {
        "scope": "SYNTHETIC_ONLY", "training_admission": "NOT_AUTHORIZED",
        "hardware": cpu_record(), "runtime": environment(), "MKL_CBWR": os.environ["MKL_CBWR"],
        "fp32": [replay(seed, wide=False) for seed in SEEDS],
        "fp64_sqrt": [replay(seed, wide=True) for seed in SEEDS],
    }
    with args.output.open("xb") as f:
        f.write(serialized(report))


if __name__ == "__main__":
    main()
