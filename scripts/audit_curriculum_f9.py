"""Audit exact f8 observations, retain failed legacy replay, bind unsigned candidate.
Standard library only. No model loading, training, or authorization.
"""
import argparse
from io import BytesIO
from pathlib import Path
import zipfile

from scripts import audit_curriculum_f6 as f6
from scripts import audit_curriculum_runtime_matrix as matrix

PINS={
 "matrix_a":(16382640838,319962,"1be79f99188599317041c9ab202d38f7479bcf417a4412a4c739a0a20e0120ba"),
 "matrix_b":(16380879217,319962,"e03c7440ef115de1e6e76e6659b145a3face044e4b2d7b97e321b96cd196c3cd"),
 "preflight_a":(16382635819,4807,"cc31222b1510256168ae9491fb7bca09f5d6ed9ac1e946389a81996894422078"),
 "preflight_b":(16381023889,4807,"553ead3a89b3ede459947a4124c42329495487ff93abf293f008fba67ed93e6f"),
 "comparison":(16381371547,651,"3e61da7523df5632a791ddbc47709e9c040a5a71c5d3a67c79945bb8bd190440"),
 "legacy_drift":(16381513104,304667,"87a62d07018f7745fff3f64aa3518294981c54d00033442f94fe10282e433614"),
}
require=f6.require

def pinned(path,name):
    _,size,sha=PINS[name]
    p=Path(path)
    require(p.is_file() and not p.is_symlink() and p.stat().st_size==size,"Pinned archive size/path drift")
    with p.open("rb") as handle:
        raw=handle.read(size+1)
    require(len(raw)==size and f6.digest(raw)==sha,"Pinned archive SHA drift: "+name)
    return raw

def members(raw,expected):
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(len(z.namelist())==len(expected) and set(z.namelist())==expected,
                "Unexpected archive member set")
        result={}
        for n in expected:
            i=z.getinfo(n)
            require(not i.is_dir() and not i.flag_bits&1 and 0<i.file_size<=1024*1024,
                    "Archive member bounds")
            result[n]=z.read(i)
        return result

def build(a):
    original=f6.archive(a.original)
    request=f6.review_scope(original,a.contracts)
    ma=matrix.read_matrix(BytesIO(pinned(a.matrix_a,"matrix_a")))
    mb=matrix.read_matrix(BytesIO(pinned(a.matrix_b,"matrix_b")))
    require(set(ma)==set(mb) and len(ma)==19 and ma==mb,"Candidate matrix member drift")
    ca=f6.audit_archive(ma);cb=f6.audit_archive(mb)
    require(ca==cb and ca["totals"]["updates"]==384,"Candidate trace drift")
    comparison=f6.obj(members(pinned(a.comparison,"comparison"),{"comparison.json"})["comparison.json"])
    recomputed=matrix.compare(BytesIO(pinned(a.matrix_a,"matrix_a")),BytesIO(pinned(a.matrix_b,"matrix_b")))
    require(comparison==recomputed and comparison["candidate_cross_job_status"]=="EXACT_MATCH",
            "Comparison report drift")
    pre_a=members(pinned(a.preflight_a,"preflight_a"),{"runtime.json"})["runtime.json"]
    pre_b=members(pinned(a.preflight_b,"preflight_b"),{"runtime.json"})["runtime.json"]
    require(pre_a==pre_b,"Production preflight report drift")
    pre=f6.obj(pre_a)
    require(pre["request_sha256"]==request["request_sha256"] and pre["prepared_groups"]==576
            and pre["production_optimizer_returns"]==0 and pre["historical_forward_performed"] is False
            and pre["training_admission"]=="NOT_AUTHORIZED","Production preflight scope drift")
    profiles=[]
    require(len(pre["runtime_guards"])==len(request["contracts"])==9,"Profile coverage drift")
    for record,c in zip(pre["runtime_guards"],request["contracts"]):
        p,r=record["profile"],record["receipt"]
        e=p["environment"]
        require((record["seed"],record["arm"])==(c["seed"],c["arm"])
                and p["contract_sha256"]==r["contract_sha256"]==c["contract_sha256"]
                and f6.digest(f6.canonical(p))==r["profile_sha256"]
                and f6.digest(f6.canonical(pre["hardware"]))==p["hardware_sha256"]
                and p["initial_model"]["state_sha256"]==r["model_state_sha256"]==f6.PARENT_STATE
                and p["initial_model"]["topology_sha256"]==f6.PARENT_TOPOLOGY
                and e["torch_threads"]==e["torch_interop_threads"]==1 and e["mkldnn_enabled"] is False
                and record["update_denial"]=="PASS" and record["approved_profile"]=="NOT_ESTABLISHED"
                and p["scope"]=="PREPARATION_ONLY" and r["training_admission"]=="NOT_AUTHORIZED",
                "Production profile scope/pin drift")
        profiles.append({"seed":c["seed"],"arm":c["arm"],"contract_sha256":c["contract_sha256"],
                         "runtime_profile_sha256":r["profile_sha256"],"hardware_sha256":p["hardware_sha256"]})
    drift=members(pinned(a.legacy_drift,"legacy_drift"),set(f6.MEMBERS)|{"f6-audit.json","archived-rehearsal-audit.json"})
    require(f6.obj(drift["f6-audit.json"])["fresh_hosted_comparison"]["status"]=="DRIFT_DETECTED",
            "Legacy failed replay scope drift")
    changes=[]
    for seed in f6.SEEDS:
        n=f"synthetic-traces/{seed}-binding.json"
        old,new=f6.obj(original[n]),f6.obj(drift[n])
        require(old["contract"]==new["contract"],"Legacy contract drift")
        old_env,new_env=old["profile"]["environment"],new["profile"]["environment"]
        delta={k:[old_env[k],new_env[k]] for k in old_env if old_env[k]!=new_env[k]}
        require(delta=={"torch_interop_threads":[4,2]},"Legacy runtime difference drift")
        changes.append({"seed":seed,"changed_fields":delta})
    candidate={"schema":"sagallm-unsigned-runtime-candidate-v1",
               "request_sha256":request["request_sha256"],"profiles":profiles,
               "wheel_lock_sha256":request["wheel_lock_sha256"],
               "evaluation_proposal_sha256":request["evaluation_proposal_sha256"],
               "observed_runtime":pre["runtime_guards"][0]["profile"]["environment"],
               "observed_hardware":pre["hardware"],"source_run":48503973635,
               "source_archives":{name:{"artifact_id":v[0],"size":v[1],"sha256":v[2]}
                                  for name,v in PINS.items()},
               "approval":"PENDING","full_platform_lock":"NOT_ESTABLISHED",
               "training_admission":"NOT_AUTHORIZED"}
    candidate["candidate_sha256"]=f6.digest(f6.serialized(candidate))
    return {"schema":"sagallm-curriculum-f9-audit-v1","candidate":candidate,
            "recorded_candidate_updates":768,"matching_matrix_members":19,
            "matching_production_profiles":9,"legacy_runtime_differences":changes,
            "legacy_exact_match":"FAILED","root_cause":"NOT_ESTABLISHED",
            "cross_platform_reproducibility":"NOT_ESTABLISHED","training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in (*PINS,"original","contracts","output"):
        p.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit("f9 BLOCKED: training not authorized")
    r=build(a)
    with a.output.open("xb") as f:f.write(f6.serialized(r))
    print("Verified 768 recorded synthetic updates, nine candidate profiles; NOT_AUTHORIZED")

if __name__=="__main__":main()
