"""Read-only preparation of all nine production contracts, no forward/update."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from sagallm import java_curriculum_rights as rights
from sagallm import java_diverse_corpus as corpus
from sagallm.curriculum_response_accumulation import (_load_v018_tokenizer,
    prepare_v018_scheduled_group)
from sagallm.curriculum_update_trace import prepared_entry, plan_pin
from sagallm.curriculum_runtime import contract_digest
from scripts import audit_curriculum_f6 as f6
from scripts import audit_curriculum_pilot_inputs as inputs
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_final_preflight as f4
from scripts import audit_v018_training as historical
from scripts.audit_curriculum_execution_contract import OPTIMIZER, LR

require=rights.require

def bind_contract(contract, index, tok, raw):
    require(contract_digest(contract)==contract["contract_sha256"]
            and plan_pin(contract["trace_plan"])==contract["trace_plan_sha256"]
            and contract["optimizer"]==OPTIMIZER and contract["lr_schedule"]==LR
            and contract["per_update_lr"]==[0.00004]*64
            and len(contract["trace_plan"])==64
            and contract["training_admission"]=="NOT_AUTHORIZED",
            "Production contract drift")
    plan=contract["trace_plan"]
    groups=[]
    for entry in plan:
        group=[]
        for key in entry["row_sha256"]:
            require(key in index,"Scheduled TRAIN row missing")
            row=index[key]
            group.append(inputs.measure(row,tok))
        groups.append(group)
    require(pilot.digest(groups)==contract["schedule_sha256"],"Schedule reconstruction drift")
    for i,entry in enumerate(plan):
        ids=entry["row_sha256"]
        rows,meta=prepare_v018_scheduled_group([index[h] for h in ids],
            schedule=groups,expected_schedule_sha256=contract["schedule_sha256"],
            update_index=i,tokenizer_bytes=raw)
        require(prepared_entry(rows,ids,entry["microbatch_size"])[0]==entry
                and meta["tokenizer_runtime_version"]==contract["tokenizer_runtime_version"]
                and meta["tokenizer_vocab_size"]==contract["tokenizer_vocab_size"]
                and meta["tokenizer_sha256"]==contract["tokenizer_sha256"],
                "Production encoded group drift")
    return {"seed":contract["seed"],"arm":contract["arm"],
            "contract_sha256":contract["contract_sha256"],
            "schedule_sha256":contract["schedule_sha256"],
            "trace_plan_sha256":contract["trace_plan_sha256"],"prepared_groups":64,
            "prepared_rows":sum(len(e["row_sha256"]) for e in plan),
            "prepared_supervised_tokens":sum(e["supervised_tokens"] for e in plan),
            "optimizer_returns":0}

def build(args):
    source=f6.archive(args.rehearsal)
    request=f6.review_scope(source,args.contracts)
    contracts=f6.obj(f6.read_bundle(args.contracts,size=f6.F1_SIZE,zip_sha=f6.F1_ZIP,
                  members={f6.F1_MEMBER:f6.F1_SHA})[f6.F1_MEMBER])["contracts"]
    inv=rights.inventory(rights.read_report(args.refinement))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        tok_path,manifest=inputs.parent_inputs(args.parent,root)
        raw=tok_path.read_bytes()
        tok,_=_load_v018_tokenizer(raw)
        with zipfile.ZipFile(args.parent) as z:
            info=z.getinfo(f4.BEST_MEMBER)
            require(0<info.file_size<=f4.MAX_CHECKPOINT and not info.flag_bits&1,"Parent bounds")
            parent_raw=z.read(info)
        parent=f4.inspect_checkpoint(parent_raw,expected_sha256=historical.BEST,
            expected_parameters=1722048,context=384,tokenizer_vocab=tok.vocab_size,
            tokenizer_sha256=historical.TOKENIZER)
        require(parent==request["parent"],"Parent fingerprint drift")
        data=root/"canonical"
        corpus.build_java_diverse_corpus(data)
        corpus.verify_java_diverse_corpus(data)
        require((data/"manifest.json").read_bytes()==manifest,"Canonical manifest drift")
        train=(data/"train.jsonl").read_bytes()
        meta=json.loads(manifest)["files"]["train"]
        require(rights.sha(train)==meta["sha256"],"TRAIN digest drift")
        index={}
        for line in train.splitlines():
            row=json.loads(line)
            key=inputs.row_hash(row)
            require(key not in index,"Duplicate TRAIN row")
            index[key]=row
        require(len(index)==17080,"Canonical TRAIN coverage drift")
        candidates=inputs.reconstruct_candidates(inv)
        require(len(candidates)==16 and not set(index)&set(candidates),"Candidate collision")
        merged={**index,**candidates}
        records=[]
        for c in contracts:
            require(c["parent_checkpoint_sha256"]==historical.BEST
                    and c["data_manifest_sha256"]==historical.DATA
                    and c["tokenizer_sha256"]==historical.TOKENIZER
                    and c["context"]==384 and c["device"]=="cpu" and c["dtype"]=="float32",
                    "Production scope drift")
            used={h for e in c["trace_plan"] for h in e["row_sha256"]}
            require(len(used&set(candidates))==(16 if c["arm"]==f6.ARMS[1] else 0),
                    "Treatment/control candidate membership drift")
            records.append(bind_contract(c,merged,tok,raw))
    return {"schema":"sagallm-curriculum-production-binding-v1",
            "request_sha256":request["request_sha256"],"parent":parent,"contracts":records,
            "prepared_groups":sum(x["prepared_groups"] for x in records),
            "production_optimizer_returns":0,"historical_forward_performed":False,
            "validation_or_test_encoding":"NOT_RUN","training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("rehearsal","contracts","refinement","parent","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit("Production binding BLOCKED: training not authorized")
    result=build(a)
    with a.output.open("xb") as f:f.write(pilot.serialized(result))
    print("Verified production preparation groups:",result["prepared_groups"])

if __name__=="__main__":main()
