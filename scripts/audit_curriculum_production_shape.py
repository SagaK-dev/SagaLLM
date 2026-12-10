"""Production-shaped synthetic training smoke test, never historical training.

Fixed random initialization and generated token IDs only. Four updates,
including context-limit sequences and uneven microbatches. No historical
checkpoint, corpus, evaluation split, grant or model promotion is accepted.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import random
import tempfile

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import (RuntimeGuard, SCHEMA, environment,
    model_snapshot, seed_state, contract_digest, profile_pin)
from sagallm.curriculum_update_trace import (CurriculumUpdateTrace,
    prepared_entry, traced_update, verify_trace, plan_pin)
from sagallm.curriculum_pilot_engine import score_validation, snapshot_checkpoint, validation_pin
from sagallm.exposure_trace import canonical, digest, require
from scripts.audit_curriculum_execution_contract import OPTIMIZER
from scripts.audit_curriculum_pilot_design import serialized

CFG=ModelConfig(vocab_size=2048,hidden_size=192,num_layers=4,num_heads=4,
                num_kv_heads=2,intermediate_size=384,max_position_embeddings=384)
SEED=17
LR=0.00004
LENGTHS=((16,32,64,384),(24,48,96,192,383,384),
         (16,64,128,384),(24,48,96,192,383,384))

def row(namespace,i,j,length):
    require(1<=length<=384,"Invalid synthetic length")
    generator=torch.Generator(device="cpu").manual_seed(int(digest(canonical([namespace,i,j]))[:15],16))
    ids=torch.randint(4,2048,(length+1,),generator=generator)
    ids[0],ids[-1]=1,2
    n=min(length,2+((i+j)%7))
    y=ids[1:].clone()
    y[:-n]=-100
    x=ids[:-1]
    return {"x":x,"y":y,"response_tokens":n},digest(canonical([namespace,i,j,x.tolist(),y.tolist()]))

def build(output):
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    groups=[]; hashes=[]
    for i,lengths in enumerate(LENGTHS):
        items=[row("shape-train",i,j,n) for j,n in enumerate(lengths)]
        groups.append([r for r,_ in items]);hashes.append([h for _,h in items])
    validation,val_ids=map(list,zip(*(row("shape-validation",0,j,384 if j==0 else 8+j%24) for j in range(228))))
    require(not {h for group in hashes for h in group}&set(val_ids)
            and len(set(val_ids))==228,"Synthetic membership collision")
    torch.manual_seed(71)
    model=SagaTransformer(CFG)
    initial=model_snapshot(model)
    require(initial["parameter_count"]==1722048,"Production shape parameter drift")
    opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(0.9,0.999),eps=1e-8,
        weight_decay=0.01,amsgrad=False,maximize=False,foreach=False,fused=False,
        capturable=False,differentiable=False)
    plan=[prepared_entry(r,h,4)[0] for r,h in zip(groups,hashes)]
    c={"seed":SEED,"arm":"synthetic","context":384,"device":"cpu","dtype":"float32",
       "tokenizer_vocab_size":2048,"optimizer":deepcopy(OPTIMIZER),
       "per_update_lr":[LR]*len(plan),"trace_plan":plan,"training_admission":"NOT_AUTHORIZED"}
    c["contract_sha256"]=contract_digest(c)
    p={"schema":SCHEMA,"contract_sha256":c["contract_sha256"],"environment":environment(),
       "initial_model":initial,"rng":seed_state(SEED),"scope":"SYNTHETIC_ONLY"}
    torch.manual_seed(SEED);random.seed(SEED)
    guard=RuntimeGuard(model,opt,c,p,expected_contract_sha256=c["contract_sha256"],
                       expected_profile_sha256=profile_pin(p))
    output=Path(output)
    output.mkdir(mode=0o700)
    validation_pin_before=validation_pin(validation,val_ids)
    records=[]
    # Checkpoint bytes are verified by the shared writer, but never exported.
    with tempfile.TemporaryDirectory() as tmp:
        def validate(step):
            require(validation_pin(validation,val_ids)==validation_pin_before,"Validation mutation")
            values=score_validation(model,validation)
            snap=snapshot_checkpoint(model,guard,step,Path(tmp)/f"step-{step}.pt")
            records.append({"step":step,**values,"state_sha256":snap["state_sha256"],
                            "checkpoint_sha256":snap["sha256"]})
        validate(0)
        with CurriculumUpdateTrace(output/"updates.jsonl",plan,contract_sha256=c["contract_sha256"],
                                  expected_lrs=c["per_update_lr"],runtime_sha256=profile_pin(p)) as trace:
            for rows,ids in zip(groups,hashes):
                traced_update(model,opt,trace,rows,ids,runtime_guard=guard)
            trace.stop()
        validate(len(plan))
    journal=verify_trace(output/"updates.jsonl",plan,contract_sha256=c["contract_sha256"],
                         expected_lrs=c["per_update_lr"],runtime_sha256=profile_pin(p))
    require(journal["optimizer_returns"]==4 and journal["rows"]==20
            and journal["microbatches"]==6 and journal["stop_reason"]=="PLAN_COMPLETE"
            and guard.next_update==4 and initial["state_sha256"]!=guard.state_sha256,
            "Production shape smoke incomplete")
    require(records[-1]["state_sha256"]==guard.state_sha256,"Final checkpoint drift")
    result={"schema":"sagallm-production-shape-synthetic-v1",
            "scope":"SYNTHETIC_ONLY","parameter_count":initial["parameter_count"],
            "context":384,"vocabulary":2048,"max_train_sequence":384,
            "validation_rows":228,"validation_tensor_sha256":validation_pin_before,
            "validation":records,"journal":journal,"contract":c,"profile":p,
            "last_model_sha256":guard.state_sha256,"last_optimizer_sha256":guard.optimizer_sha256,
            "historical_checkpoint_loaded":False,"real_training":False,
            "real_validation_or_test_scoring":"NOT_RUN","training_admission":"NOT_AUTHORIZED"}
    with (output/"report.json").open("xb") as f:f.write(serialized(result))
    print("Production-shaped synthetic smoke: 4 updates, 228 synthetic validation rows, NOT_AUTHORIZED")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    build(a.output)

if __name__=="__main__":
    main()
