"""Standard-library independent replay of pinned f5 evidence and unsigned review scope.

No torch import, checkpoint loading, evaluation or authorization. A fresh
hosted replay can be compared to the archive without claiming platform-wide
determinism. Only recorded observations are audited.
"""
import argparse
import json
import math
from pathlib import Path
import re

from scripts import audit_curriculum_f5_evidence as f4
from scripts.audit_curriculum_f5_evidence import digest, require, read_bundle

RUN=48253123919
JOB=148128166764
ARTIFACT=16259184406
HEAD="766e9e3ae719d0575edb4657ef12b78dffc38c69"
SIZE=298934
ZIP_SHA="9a5dd5501e32e4d4d46ee48469484dea80f8a199911d392ffb6e22d4fc26b04f"
SEEDS=(17,29,43)
TRACES={
    17:("ebaaaedbf73b68b27c72237f8ac0c6223546557b69e87642a345f893c8986d9c","44c4d1ea6459c4ec7ddde64f298010834704a242dcabc4602b7a3a34ba386ed9"),
    29:("513a5efd7bdc52ab9922e249ee3dad81e06b1c1612bdead7678448654654f541","7e0d5761d1fec364011dc67702be85c88e1933d62fe08204c0459fdb1e9bc247"),
    43:("ed2ded86830d34946404157cb3d27df851c5d468926870d2c48a2479ea3a7c8e","6cfe23926aa63291debdcba3dbd5e21b106020b0eecf437fc330817895e1bf52"),
}
MEMBERS={
    "evidence-comparison.json":"0755fcc8d91a639527d4aae47c26dd11e859281f5d142783e95c424f0f4392db",
    "fresh-preflight.json":f4.MEMBERS["curriculum-final-preflight.json"],
    "installed.txt":f4.MEMBERS["installed.txt"],
    "platform-observed.txt":f4.MEMBERS["platform-observed.txt"],
    "synthetic-rehearsal.json":"012aa25be8bd84de46bca4c5599ffec9e12d1ab60c3e0bb879b1ec62a871dc93",
}
for seed,(trace,binding) in TRACES.items():
    for suffix in ("a","b"):
        MEMBERS[f"synthetic-traces/{seed}-{suffix}.jsonl"]=trace
    MEMBERS[f"synthetic-traces/{seed}-binding.json"]=binding
F1_SIZE=127242
F1_ZIP="31ef339fefbaf27e1fa6fb58967edc0b2f8b4e8cff507143d2c220dd6a4dbcbb"
F1_MEMBER="curriculum-execution-contract.json"
F1_SHA="9bec9359400e7dc2f2c6f42ce2092455f391112fbc22888057696ed584f7a220"
PARENT_STATE="cea5e2017b62ae42b16cd44b2368f7530b71c8915a52e56027aa72f76dd842ed"
PARENT_TOPOLOGY="d073c85030639f84e7879412825b9fe2fb1bcdba2b9eb1631a85f0906bc2f57b"
EVAL_SHA="4199c914a96700b8d78719d77389732ff245d9e0451e384bc878d6d056bc5bbf"
MEMBERSHIP="8e19a76ee86f816efb2248704c2c2ebc8aeeb34116678574435343521b16ea72"
ARMS=("canonical_only_control","canonical_with_replacement_treatment","token_matched_control")
DENIED="NOT_AUTHORIZED"


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                      allow_nan=False).encode("utf8")


def serialized(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf8")


def obj(raw):
    value=json.loads(raw)
    require(serialized(value)==raw,"Report serialization drift")
    return value


def is_sha(v):
    return type(v) is str and re.fullmatch("[0-9a-f]{64}",v) is not None


def finite(v):
    return type(v) is float and math.isfinite(v) and v>=0


def contract_pin(c):
    return digest(serialized({k:v for k,v in c.items() if k!="contract_sha256"}))


def audit_trace(raw, binding, run):
    c,p=binding["contract"],binding["profile"]
    plan=c["trace_plan"]
    require(c["contract_sha256"]==contract_pin(c)==run["contract_sha256"]
            and digest(canonical(p))==run["profile_sha256"]
            and digest(canonical(plan))==run["plan_sha256"]
            and p["contract_sha256"]==c["contract_sha256"]
            and p["scope"]=="SYNTHETIC_ONLY" and c["arm"]=="synthetic"
            and c["seed"]==run["seed"] and c["training_admission"]==DENIED
            and "parent_checkpoint_sha256" not in c and c["context"]==16
            and c["device"]=="cpu" and c["dtype"]=="float32"
            and c["per_update_lr"]==[0.00004]*64 and len(plan)==64
            and p["initial_model"]["parameter_count"]==2864
            and p["initial_model"]["state_sha256"]==run["initial_model_sha256"],
            "Synthetic contract/profile drift")
    require(raw.endswith(b"\n") and digest(raw)==run["journal"]["trace_sha256"],
            "Trace byte pin drift")
    lines=raw.splitlines()
    require(len(lines)==194,"Trace event count drift")
    es=[]
    prev="0"*64
    for i,line in enumerate(lines):
        e=json.loads(line)
        require(canonical(e)==line and e["seq"]==i and e["prev_sha256"]==prev
                and set(e)=={"seq","prev_sha256","kind","payload","event_sha256"},
                "Trace order/serialization drift")
        prev=digest(canonical({k:v for k,v in e.items() if k!="event_sha256"}))
        require(prev==e["event_sha256"],"Trace event digest drift")
        es.append(e)
    require(es[0]["kind"]=="header" and es[0]["payload"]=={
        "schema":"sagallm-curriculum-update-trace-v1","plan_sha256":run["plan_sha256"],
        "contract_sha256":run["contract_sha256"],"runtime_sha256":run["profile_sha256"],
        "training_admission":DENIED},"Trace header drift")
    require(es[-1]["kind"]=="stop" and es[-1]["payload"]=={
        "reason":"PLAN_COMPLETE","optimizer_returns":64}
        and prev==run["journal"]["tip_sha256"],"Trace finalization drift")
    totals={"rows":0,"supervised_tokens":0,"microbatches":0,"padded_positions":0}
    seen=set()
    state={0:p["initial_model"]["state_sha256"]}
    for i,entry in enumerate(plan):
        a,b,r=es[1+3*i:4+3*i]
        require([a["kind"],b["kind"],r["kind"]]==["intent","backward","optimizer_returned"],
                "Trace transition drift")
        q,w,u=a["payload"],b["payload"],r["payload"]
        require(q["entry"]==entry and q["update"]==i and q["lr"]==c["per_update_lr"][i]
                and w["intent_sha256"]==a["event_sha256"] and w["packed"]==q["packed"]
                and u["backward_sha256"]==b["event_sha256"] and u["adamw_step"]==u["optimizer_returns"]==i+1
                and finite(w["loss"]) and finite(w["clip_norm"])
                and is_sha(u["model_state_sha256"]) and is_sha(u["optimizer_state_sha256"]),
                "Trace update receipt drift")
        hs=entry["row_sha256"]
        n=4 if i%2==0 else 6
        require(len(hs)==len(set(hs))==n and all(is_sha(h) for h in hs)
                and not seen.intersection(hs) and entry["microbatch_size"]==4,
                "Synthetic row coverage drift")
        seen.update(hs)
        packed=q["packed"]
        require(len(packed)==(n+3)//4,"Microbatch count drift")
        for j,m in enumerate(packed):
            x,y=m["shape"]
            require(type(x) is type(y) is int and x==min(4,n-4*j) and 1<=y<=16
                    and type(m["supervised_tokens"]) is int and x<=m["supervised_tokens"]<=x*y
                    and is_sha(m["input_sha256"]) and is_sha(m["labels_sha256"]),
                    "Packed observation drift")
        tokens=sum(m["supervised_tokens"] for m in packed)
        padded=sum(m["shape"][0]*m["shape"][1] for m in packed)
        require(tokens==entry["supervised_tokens"] and padded==entry["padded_positions"],
                "Packed accounting drift")
        totals["rows"]+=n
        totals["supervised_tokens"]+=tokens
        totals["microbatches"]+=len(packed)
        totals["padded_positions"]+=padded
        state[i+1]=u["model_state_sha256"]
    require(totals=={"rows":320,"supervised_tokens":960,"microbatches":96,"padded_positions":3584}
            and all(run["journal"][k]==v for k,v in totals.items())
            and run["journal"]["optimizer_returns"]==64
            and run["journal"]["pending_update"] is None
            and run["journal"]["stop_reason"]=="PLAN_COMPLETE"
            and run["journal"]["authenticated_attestation"] is False
            and run["journal"]["historical_exposure_verified"] is False
            and state[64]==run["last_model_sha256"]
            and es[-2]["payload"]["optimizer_state_sha256"]==run["last_optimizer_sha256"],
            "Trace total or final state drift")
    vals=run["validation"]
    require([v["update"] for v in vals]==[0,16,32,48,64]
            and all(finite(v["loss"]) and v["model_state_sha256"]==state[v["update"]] for v in vals)
            and min(vals,key=lambda v:(v["loss"],v["update"]))==run["selected"]
            and finite(run["synthetic_final_check_loss"]),"Validation selection drift")
    return {"seed":run["seed"],"events":len(es),"updates":64,**totals,
            "selected_update":run["selected"]["update"],"trace_sha256":digest(raw)}


def archive(path):
    return read_bundle(path,size=SIZE,zip_sha=ZIP_SHA,members=MEMBERS)


def audit_archive(data):
    report=obj(data["synthetic-rehearsal.json"])
    require(report["schema"]=="sagallm-curriculum-integrated-rehearsal-v1"
            and report["status"]=="SYNTHETIC_REHEARSAL_COMPLETE"
            and report["synthetic_optimizer_returns"]==384
            and report["same_process_repetitions"]==2
            and report["historical_checkpoint_loaded"] is False
            and report["real_curriculum_training"] is False
            and report["real_validation_or_test_scoring"]=="NOT_RUN"
            and report["cross_platform_reproducibility"]=="NOT_ESTABLISHED"
            and report["training_admission"]==DENIED
            and [r["seed"] for r in report["runs"]]==list(SEEDS),
            "Rehearsal scope drift")
    counts=[]
    for run in report["runs"]:
        seed=run["seed"]; prefix=f"synthetic-traces/{seed}"
        raw=data[prefix+"-binding.json"]
        require(digest(raw)==run["binding_sha256"],"Binding digest drift")
        binding=obj(raw)
        a=data[prefix+"-a.jsonl"]; b=data[prefix+"-b.jsonl"]
        require(a==b,"Paired trace mismatch")
        for trace in (a,b):
            counts.append(audit_trace(trace,binding,run))
    require(len({r["validation_membership_sha256"] for r in report["runs"]})==
            len({r["final_check_membership_sha256"] for r in report["runs"]})==1,
            "Synthetic evaluation membership drift")
    return {"traces":counts,"totals":{k:sum(r[k] for r in counts) for k in
            ("events","updates","rows","supervised_tokens","microbatches","padded_positions")}}


def review_scope(data, f1_path):
    fresh=obj(data["fresh-preflight.json"])
    comparison=obj(data["evidence-comparison.json"])
    parent=fresh["parent"]
    evaluation=fresh["evaluation_proposal"]
    require(parent==comparison["parent"] and parent["state_sha256"]==PARENT_STATE
            and parent["topology_sha256"]==PARENT_TOPOLOGY
            and parent["checkpoint_sha256"]==f4.PARENT_SHA
            and parent["approval"]=="NOT_ESTABLISHED"
            and parent["forward_performed"] is False and parent["training_performed"] is False
            and evaluation["proposal_sha256"]==comparison["evaluation_proposal_sha256"]==EVAL_SHA
            and digest(serialized({k:v for k,v in evaluation.items() if k!="proposal_sha256"}))==EVAL_SHA
            and evaluation["protocol_approval"]=="NOT_ESTABLISHED"
            and evaluation["evaluation_scoring"]=="NOT_RUN"
            and comparison["same_observed_runtime"] is True
            and comparison["same_platform_record"] is True
            and comparison["wheel_count"]==30
            and comparison["wheel_lock_sha256"]==f4.MEMBERS["requirements.lock"],
            "Parent/evaluation/environment evidence drift")
    f1=obj(read_bundle(f1_path,size=F1_SIZE,zip_sha=F1_ZIP,
                       members={F1_MEMBER:F1_SHA})[F1_MEMBER])
    require(f1["training_admission"]==DENIED and f1["membership_sha256"]==MEMBERSHIP
            and [(c["seed"],c["arm"]) for c in f1["contracts"]]==
                [(s,a) for s in SEEDS for a in ARMS],"Production contract coverage drift")
    items=[]
    for c in f1["contracts"]:
        require(c["contract_sha256"]==contract_pin(c)
                and digest(canonical(c["trace_plan"]))==c["trace_plan_sha256"]
                and len(c["trace_plan"])==64 and c["parent_checkpoint_sha256"]==f4.PARENT_SHA
                and c["training_admission"]==DENIED,"Production contract binding drift")
        items.append({k:c[k] for k in ("seed","arm","contract_sha256","trace_plan_sha256")})
    scope={"schema":"sagallm-curriculum-approval-request-v1","membership_sha256":MEMBERSHIP,
           "contracts":items,"planned_updates":576,"parent":parent,
           "evaluation_proposal_sha256":EVAL_SHA,"wheel_lock_sha256":comparison["wheel_lock_sha256"],
           "platform_record_sha256":MEMBERS["platform-observed.txt"],
           "pending_review_packet_sha256":fresh["review"]["packet_sha256"],
           "rights_decisions_required":24,"semantic_decisions_required":16,
           "compute_matched":"NOT_ESTABLISHED","approval":"PENDING",
           "training_admission":DENIED}
    return {**scope,"request_sha256":digest(serialized(scope))}


def compare_fresh(data, directory):
    # The f5 archive came from a separate hosted run. Fresh f5 execution
    # must match all synthetic reports/traces/bindings, not only losses.
    root=Path(directory)
    names=[n for n in MEMBERS if n=="synthetic-rehearsal.json" or n.startswith("synthetic-traces/")]
    matches={}
    for name in names:
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size<=1024*1024,
                "Missing or unsafe fresh evidence")
        matches[name]=digest(p.read_bytes())==MEMBERS[name]
    return {"status":"EXACT_MATCH" if all(matches.values()) else "DRIFT_DETECTED",
            "members":matches,"cross_platform_reproducibility":"NOT_ESTABLISHED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","contracts","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--fresh",type=Path)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit("f6 BLOCKED: training not authorized")
    data=archive(a.archive)
    result={"schema":"sagallm-curriculum-f6-audit-v1",
            "source":{"run_id":RUN,"job_id":JOB,"artifact_id":ARTIFACT,"head":HEAD,
                      "zip_sha256":ZIP_SHA,"members":MEMBERS},
            "recorded_rehearsal":audit_archive(data),
            "unsigned_approval_request":review_scope(data,a.contracts),
            "fresh_hosted_comparison":compare_fresh(data,a.fresh) if a.fresh else {"status":"NOT_RUN"},
            "historical_training_verified":False,"training_admission":DENIED,
            "real_curriculum_training":False,"independent_evaluation":"NOT_RUN"}
    with a.output.open("xb") as f:f.write(serialized(result))
    print("Archived synthetic optimizer returns:",result["recorded_rehearsal"]["totals"]["updates"])
    if a.fresh and result["fresh_hosted_comparison"]["status"]!="EXACT_MATCH":
        raise SystemExit("Fresh synthetic replay drift; training remains NOT_AUTHORIZED")


if __name__=="__main__":
    main()
