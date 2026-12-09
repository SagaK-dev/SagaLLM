"""64-update synthetic-only integration rehearsal, not a production trainer.

No dataset/parent inputs, real held-out rows, Java execution or admission.
The seed, synthetic rows and model config are fixed in this module.
"""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import random
import shutil
import tempfile

import torch
from torch.nn import functional as F

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import (RuntimeGuard, SCHEMA, environment, seed_state,
    model_snapshot, profile_pin, contract_digest)
from sagallm.curriculum_update_trace import (CurriculumUpdateTrace, prepared_entry,
    traced_update, verify_trace, plan_pin)
from sagallm.exposure_trace import canonical, digest, require
from sagallm.java_instruction_sft import pack
from scripts.audit_curriculum_execution_contract import OPTIMIZER
from scripts.audit_curriculum_pilot_design import serialized

SEEDS=(17,29,43)
STEPS=64
VALIDATE=(0,16,32,48,64)
LR=0.00004
CFG=ModelConfig(vocab_size=32,hidden_size=16,num_layers=1,num_heads=2,
                num_kv_heads=1,intermediate_size=32,max_position_embeddings=16)


def fixture_row(namespace, i, j):
    # Private generator, no global RNG use. Never accepts raw data.
    ids_seed=int(digest(canonical([namespace,i,j]))[:15],16)
    rng=torch.Generator(device="cpu").manual_seed(ids_seed)
    length=5+(i+j*3)%8
    ids=torch.randint(4,32,(length+1,),generator=rng)
    ids[0],ids[-1]=1,2
    n=2+(i+j)%3
    y=ids[1:].clone()
    y[:-n]=-100
    row={"x":ids[:-1],"y":y,"response_tokens":n}
    key=digest(canonical({"fixture":namespace,"update":i,"row":j,
                          "x":row["x"].tolist(),"y":y.tolist()}))
    return row,key


def fixtures(seed):
    require(type(seed) is int and seed in SEEDS,"Unknown rehearsal seed")
    groups=[]; hashes=[]
    for i in range(STEPS):
        items=[fixture_row("synthetic-train-"+str(seed),i,j)
               for j in range(4 if i%2==0 else 6)]
        groups.append([r for r,_ in items]);hashes.append([h for _,h in items])
    return groups,hashes


def evaluation_rows(namespace):
    require(namespace in ("synthetic-validation","synthetic-final-check"),"Invalid synthetic split")
    return [fixture_row(namespace,0,i) for i in range(8)]


def score(model, rows):
    before=model.training
    model.eval()
    total=0.0; count=0
    try:
        with torch.inference_mode():
            for i in range(0,len(rows),4):
                x,y=pack(rows[i:i+4])
                total+=float(F.cross_entropy(model(x).logits.reshape(-1,CFG.vocab_size),
                            y.reshape(-1),ignore_index=-100,reduction="sum"))
                count+=int((y!=-100).sum())
    finally:
        model.train(before)
    require(count>0 and math.isfinite(total),"Invalid synthetic score")
    return total/count


def select_validation(records):
    require([r["update"] for r in records]==list(VALIDATE)
            and all(type(r["loss"]) is float and math.isfinite(r["loss"]) and r["loss"]>=0
                    for r in records),"Incomplete or nonfinite synthetic validation")
    return min(records,key=lambda r:(r["loss"],r["update"]))


def run_once(seed, path):
    groups,hashes=fixtures(seed)
    plan=[prepared_entry(r,h,4)[0] for r,h in zip(groups,hashes)]
    validation=evaluation_rows("synthetic-validation")
    final=evaluation_rows("synthetic-final-check")
    train_ids={h for group in hashes for h in group}
    val_ids={h for _,h in validation}
    final_ids={h for _,h in final}
    require(len(train_ids)==320 and len(val_ids)==len(final_ids)==8
            and not (train_ids&val_ids or train_ids&final_ids or val_ids&final_ids),
            "Synthetic membership overlap")
    torch.manual_seed(71)
    reference=SagaTransformer(CFG)
    expected=model_snapshot(reference)
    torch.manual_seed(71)
    model=SagaTransformer(CFG)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(0.9,0.999),eps=1e-8,
        weight_decay=0.01,amsgrad=False,maximize=False,foreach=False,fused=False,
        capturable=False,differentiable=False)
    contract={"seed":seed,"arm":"synthetic","context":16,"device":"cpu","dtype":"float32",
        "tokenizer_vocab_size":32,"optimizer":deepcopy(OPTIMIZER),"per_update_lr":[LR]*STEPS,
        "trace_plan":plan,"training_admission":"NOT_AUTHORIZED"}
    contract["contract_sha256"]=contract_digest(contract)
    profile={"schema":SCHEMA,"contract_sha256":contract["contract_sha256"],
        "environment":environment(),"initial_model":expected,"rng":seed_state(seed),
        "scope":"SYNTHETIC_ONLY"}
    pin=profile_pin(profile)
    torch.manual_seed(seed);random.seed(seed)
    guard=RuntimeGuard(model,opt,contract,profile,
        expected_contract_sha256=contract["contract_sha256"],expected_profile_sha256=pin)
    records=[];snapshots={}
    def validate(step):
        state=model_snapshot(model)["state_sha256"]
        value=score(model,[r for r,_ in validation])
        require(model_snapshot(model)["state_sha256"]==state,"Validation mutated model")
        records.append({"update":step,"loss":value,"model_state_sha256":state})
        snapshots[step]=deepcopy(model.state_dict())
    validate(0)
    with CurriculumUpdateTrace(path,plan,contract_sha256=contract["contract_sha256"],
                              expected_lrs=contract["per_update_lr"],runtime_sha256=pin) as trace:
        for i,(rows,ids) in enumerate(zip(groups,hashes)):
            traced_update(model,opt,trace,rows,ids,runtime_guard=guard)
            if i+1 in VALIDATE:
                validate(i+1)
        trace.stop()
        require(len(trace.events)==194,"Unexpected journal event count")
        receipts=[e["payload"] for e in trace.events if e["kind"]=="optimizer_returned"]
    result=verify_trace(path,plan,contract_sha256=contract["contract_sha256"],
                        expected_lrs=contract["per_update_lr"],runtime_sha256=pin)
    require(result["stop_reason"]=="PLAN_COMPLETE" and result["optimizer_returns"]==STEPS
            and result["rows"]==320 and result["microbatches"]==96
            and result["supervised_tokens"]==sum(e["supervised_tokens"] for e in plan)
            and result["padded_positions"]==sum(e["padded_positions"] for e in plan)
            and len(receipts)==guard.next_update==STEPS
            and receipts[-1]["model_state_sha256"]==guard.state_sha256
            and receipts[-1]["optimizer_state_sha256"]==guard.optimizer_sha256
            and guard.state_sha256!=expected["state_sha256"],"Rehearsal accounting drift")
    chosen=select_validation(records)
    # Freeze selection before any synthetic final-check scoring. The
    # caller compares both repetitions before it accesses final-check rows.
    summary={"seed":seed,"contract_sha256":contract["contract_sha256"],
             "profile_sha256":pin,"plan_sha256":plan_pin(plan),
             "initial_model_sha256":expected["state_sha256"],"journal":result,
             "validation_membership_sha256":digest(canonical([h for _,h in validation])),
             "final_check_membership_sha256":digest(canonical([h for _,h in final])),
             "validation":records,"selected":chosen,
             "last_model_sha256":guard.state_sha256,"last_optimizer_sha256":guard.optimizer_sha256}
    return summary,snapshots[chosen["update"]],{"contract":contract,"profile":profile}


def build(trace_dir=None):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for seed in SEEDS:
            a,weights_a,binding_a=run_once(seed,root/f"{seed}-a.jsonl")
            b,weights_b,binding_b=run_once(seed,root/f"{seed}-b.jsonl")
            require(a==b and binding_a==binding_b and (root/f"{seed}-a.jsonl").read_bytes()==
                    (root/f"{seed}-b.jsonl").read_bytes(),
                    "Same-process synthetic replay drift")
            require(all(torch.equal(weights_a[k],weights_b[k]) for k in weights_a),
                    "Selected synthetic weights drift")
            (root/f"{seed}-binding.json").write_bytes(serialized(binding_a))
            a["binding_sha256"]=digest(serialized(binding_a))
            results.append((a,weights_a))
        if trace_dir is not None:
            shutil.copytree(root,trace_dir)
    # Only after all selections are frozen, score synthetic final rows.
    final_rows=[r for r,_ in evaluation_rows("synthetic-final-check")]
    for result,weights in results:
        with torch.random.fork_rng(devices=[]):
            model=SagaTransformer(CFG)
            model.load_state_dict(weights,strict=True)
            require(model_snapshot(model)["state_sha256"]==result["selected"]["model_state_sha256"],
                    "Selected synthetic checkpoint state drift")
            result["synthetic_final_check_loss"]=score(model,final_rows)
    return {"schema":"sagallm-curriculum-integrated-rehearsal-v1",
            "status":"SYNTHETIC_REHEARSAL_COMPLETE","runs":[a for a,_ in results],
            "synthetic_optimizer_returns":2*len(SEEDS)*STEPS,
            "same_process_repetitions":2,"cross_platform_reproducibility":"NOT_ESTABLISHED",
            "historical_checkpoint_loaded":False,"real_curriculum_training":False,
            "real_validation_or_test_scoring":"NOT_RUN","independent_evaluation":"NOT_RUN",
            "training_admission":"NOT_AUTHORIZED","production_adapter":"DENY_ONLY"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--trace-dir",type=Path)
    a=p.parse_args()
    require(not a.output.exists(),"Output already exists")
    require(a.trace_dir is None or not a.trace_dir.exists(),"Trace directory already exists")
    report=build(a.trace_dir)
    with a.output.open("xb") as f:f.write(serialized(report))
    print("Synthetic optimizer returns:",report["synthetic_optimizer_returns"])


if __name__=="__main__":
    main()
