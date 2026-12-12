"""Synthetic first-update stage fingerprints for future cross-host diagnosis.

No historical checkpoint, source corpus or production authorization.
Only metadata and tensor hashes are persisted.
"""
import argparse
import hashlib
from pathlib import Path
import platform
import random
import struct

import torch

from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import model_snapshot, optimizer_state_pin, environment
from sagallm.curriculum_response_accumulation import backward_response_group
from sagallm.exposure_trace import canonical
from scripts import audit_curriculum_integrated_rehearsal as fixture
from scripts.audit_curriculum_pilot_design import serialized

def gradient_pin(model):
    h=hashlib.sha256(b"sagallm-synthetic-gradients-v1\0")
    for name,p in model.named_parameters():
        g=p.grad
        if g is None or not bool(torch.isfinite(g).all()) or g.dtype!=torch.float32:
            raise ValueError("Invalid diagnostic gradient")
        header=canonical([name,list(g.shape)])
        h.update(struct.pack("<I",len(header)));h.update(header)
        flat=g.detach().contiguous().view(-1).tolist()
        h.update(struct.pack("<"+"f"*len(flat),*flat))
    return h.hexdigest()

def cpu_record():
    result={"architecture":platform.machine(),"torch_build":torch.__config__.show(),
            "torch_parallel":torch.__config__.parallel_info(),
            "cpu_capability":torch.backends.cpu.get_cpu_capability()}
    # No host names, machine IDs, serial numbers or complete proc dumps.
    p=Path("/proc/cpuinfo")
    if p.is_file():
        wanted={"vendor_id","cpu family","model","model name","stepping","flags"}
        fields={}
        for line in p.read_text().splitlines():
            if not line.strip():break
            k,sep,v=line.partition(":")
            if sep and k.strip() in wanted:fields[k.strip()]=v.strip()
        result["cpu"]=fields
    return result

MODES={"single":(1,False),"two":(2,True),
       "one-off":(1,False),"one-on":(1,True),"two-off":(2,False),"two-on":(2,True)}


def make_trial(seed):
    """Share the fixed model, AdamW options and update groups with the CPU probe."""
    torch.manual_seed(71)
    model = SagaTransformer(fixture.CFG)
    opt = torch.optim.AdamW(
        model.parameters(), lr=fixture.LR, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0.01, amsgrad=False, maximize=False, foreach=False,
        fused=False, capturable=False, differentiable=False)
    torch.manual_seed(seed)
    random.seed(seed)
    groups, _ = fixture.fixtures(seed)
    return model, opt, groups


def build(mode):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    threads,mkldnn=MODES[mode]
    if mode in ("one-off","one-on","two-off","two-on"):
        torch.set_num_interop_threads(1)
    torch.set_num_threads(threads)
    torch.backends.mkldnn.enabled=mkldnn
    results=[]
    for seed in fixture.SEEDS:
        model, opt, groups = make_trial(seed)
        rows=groups[0]
        initial=model_snapshot(model)["state_sha256"]
        result=backward_response_group(model,rows,expected_tokens=sum(r["response_tokens"] for r in rows),
                                       microbatch_size=4)
        before_clip=gradient_pin(model)
        norm=torch.nn.utils.clip_grad_norm_(list(model.parameters()),1.0,error_if_nonfinite=True)
        after_clip=gradient_pin(model)
        opt.step()
        results.append({"seed":seed,"initial_model_sha256":initial,
            "loss":result["response_loss"],"clip_norm":float(norm),
            "before_clip_gradient_sha256":before_clip,"after_clip_gradient_sha256":after_clip,
            "model_after_update_sha256":model_snapshot(model)["state_sha256"],
            "optimizer_after_update_sha256":optimizer_state_pin(model,opt,1)})
    return {"schema":"sagallm-first-update-diagnostic-v1","mode":mode,
            "runtime":environment(),"hardware":cpu_record(),"runs":results,
            "training_admission":"NOT_AUTHORIZED","real_training":False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=tuple(MODES),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with a.output.open("xb") as f:f.write(serialized(build(a.mode)))

if __name__=="__main__":main()
