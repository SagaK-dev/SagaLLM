"""Exercise the exact production input loader without enrollment or model execution."""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from sagallm.model import SagaTransformer
from sagallm.curriculum_update_trace import prepared_entry
from sagallm.curriculum_runtime import model_snapshot
from scripts import audit_curriculum_production_binding as binding
from scripts import audit_curriculum_f6 as f6

require=f6.require

def build(args):
    source=f6.archive(args.rehearsal)
    request=f6.review_scope(source,args.contracts)
    chosen=next(c for c in request["contracts"] if c["seed"]==17 and c["arm"]==f6.ARMS[1])
    captured=[]
    def capture(model,opt,contract,parent,groups,hashes,val,val_ids,tok,approval,proposal):
        require(contract["contract_sha256"]==chosen["contract_sha256"]
                and model_snapshot(model)["state_sha256"]==f6.PARENT_STATE
                and not opt.state and len(groups)==len(hashes)==64,
                "Selected model/contract drift")
        require([prepared_entry(g,h,e["microbatch_size"])[0]
                 for g,h,e in zip(groups,hashes,contract["trace_plan"])]==contract["trace_plan"],
                "Selected encoded groups drift")
        require(len(val)==len(val_ids)==228 and len(set(val_ids))==228
                and proposal["proposal_sha256"]==f6.EVAL_SHA
                and approval["request_sha256"]==request["request_sha256"],
                "Selected Validation membership drift")
        captured.append({"seed":contract["seed"],"arm":contract["arm"],
            "contract_sha256":contract["contract_sha256"],
            "prepared_groups":len(groups),"validation_raw_membership_count":len(val),
            "validation_ordered_row_sha256":proposal["splits"]["validation"]["ordered_row_sha256"]})
    with patch.object(SagaTransformer,"forward",side_effect=AssertionError("historical forward forbidden")),          patch.object(torch.optim.AdamW,"step",side_effect=AssertionError("historical optimizer forbidden")):
        report=binding.build(args,selected_contract_sha256=chosen["contract_sha256"],capture=capture)
    require(len(captured)==1 and report["prepared_groups"]==64
            and report["production_optimizer_returns"]==0,"Selected coverage drift")
    return {"schema":"sagallm-curriculum-selected-preparation-v1","selection":captured[0],
            "production_optimizer_returns":0,"historical_forward_performed":False,
            "validation_encoding":"NOT_RUN","validation_scoring":"NOT_RUN","test_scoring":"NOT_RUN",
            "training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rehearsal","contracts","refinement","parent","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    with a.output.open("xb") as out:out.write(f6.serialized(build(a)))
    print("Selected production input loader verified without training")

if __name__=="__main__":
    main()
