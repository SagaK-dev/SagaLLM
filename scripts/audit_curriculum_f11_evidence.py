"""Verify exact f11 hosted evidence; no torch, model, or training."""
import argparse
import json
import re
from pathlib import Path
from scripts import audit_curriculum_f6 as f6
from scripts import audit_curriculum_f5_evidence as f4

RUN=48509134173
JOB=149022571822
ARTIFACT=16384609978
SIZE=621870
ZIP_SHA="08d11bae909d56e83901af4b6770ef0dc6c707e375da48fffb4eee32eda443bb"
PLATFORM="fef643e0d54f5665088b7ff863a2ba384aa3a43b25a4cd4529647df9a2ea7271"
PLATFORM_FILE="ff0de2a5b9011dcbfc514f20e66d41e61cfbde888ef36ffea15e9e08dd2bcc4b"
TESTS={
 "test_curriculum_enrolled_execution":(2,"9119b239827dba4010718f1c3ef1af70365eebd600f6bbc0e63d72573a03e357"),
 "test_curriculum_pilot_engine":(10,"bc680a3e01747fbbeb0e133b9310fdb72c02618f5d593d6a2c12dac95512fd30"),
 "test_curriculum_platform_lock":(3,"819bcd5b8cb982bb1ee085248e3c2991765e6bf21aa8d741a5a66a2046e2c9d4"),
 "test_curriculum_production_enrollment":(6,"bedc190db5a8ea0da85112a0005d2d51f16dc03992c642d60beaebc948775952"),
 "test_curriculum_runtime":(8,"3ab3f63974eabaf3ae4f754f5cf82d6e76efa34b5ab70e30a4c5f62f2fb4dad7"),
 "test_curriculum_training_grant":(8,"125a05ffcb1233449c19e4d0a7bd83722bb8917858dd3784dd0abd587cf923c7"),
 "test_curriculum_update_trace":(9,"6780decb9a2b8bcadcc03da662f2ffb566d00345d4082ec0605bd32429439251"),
}
REPLAY={"synthetic-rehearsal.json":"5753542cda3ddc89e35fb42e0307a58aa55953ff28d8b942d7c0f5de29314ce9"}
for seed,trace,binding in (
 (17,"e113872aab7af3feaeb80709f83971501adafe05246f29494087e6ac1a0ff6ef","2f5ed140ae88c9cf5cdcad8ce9ba76fe103093a54cf4230ef490fd4a0085b959"),
 (29,"76dc4e3e601d435a7c6c68cf8dc714f821a00fdb0f0dfe9dcbfd7dda14db22fd","37e206eed0cd08f60951ce1175652344c90dc27074c480f14e07818256c54d36"),
 (43,"a8b47c435521485af2713920ea6068bb126b2cee50167e00b713b3b283649cbd","b2c573f3224fbffc616ee516ab6020367032ca3f5b819f3b421ec63ec410f95d")):
    for rep in ("a","b"):REPLAY[f"synthetic-traces/{seed}-{rep}.jsonl"]=trace
    REPLAY[f"synthetic-traces/{seed}-binding.json"]=binding
PLATFORMS=("platform-candidate.json","fixed-host/platform-a.json","fixed-host/platform-b.json","fixed-host/platform-after.json")
MEMBERS={**{f"fixed-host/{rep}/{k}":v for rep in ("a","b") for k,v in REPLAY.items()},
         **{k:PLATFORM_FILE for k in PLATFORMS},
         **{k+".log":v[1] for k,v in TESTS.items()},
         "fixed-host/comparison.json":"2ed347813ec4266ff9c4fa164cace62cd94e9d8a5979a1e69ff27bf32eeb17bf",
         "selected-preparation.json":"587146151608207583093592d59adcc49896571e51d0ab1e3951e03ed5c75f93",
         "denial.txt":"1a81d684a00dbbf2a75f2d299dc2145ee911a032d721fe7d8d92aea37e993707"}
require=f6.require

def build(path,cross_host):
    data=f4.read_bundle(path,size=SIZE,zip_sha=ZIP_SHA,members=MEMBERS)
    reports=[{k:data[f"fixed-host/{rep}/{k}"] for k in REPLAY} for rep in ("a","b")]
    require(reports[0]==reports[1],"Fixed-host byte drift")
    audits=[f6.audit_archive(r) for r in reports]
    totals={k:sum(a["totals"][k] for a in audits) for k in audits[0]["totals"]}
    require(totals=={"events":2328,"updates":768,"rows":3840,"supervised_tokens":11520,
                    "microbatches":1152,"padded_positions":43008},"Recount drift")
    raw=data[PLATFORMS[0]]
    p=json.loads(raw)
    require(all(data[k]==raw for k in PLATFORMS) and f6.canonical(p)+b"\n"==raw
            and f6.digest(f6.canonical(p))==PLATFORM and p["training_admission"]=="NOT_AUTHORIZED",
            "Platform scope or digest drift")
    comparison=f6.obj(data["fixed-host/comparison.json"])
    require(comparison["platform_measurement_sha256"]==[PLATFORM]*3
            and comparison["platform_stable"] is True and comparison["status"]=="EXACT_MATCH"
            and comparison["recorded_synthetic_optimizer_returns"]==768
            and comparison["member_matches"]=={k:True for k in REPLAY},"Comparison scope drift")
    counts={}
    for name,(n,_) in TESTS.items():
        log=data[name+".log"].decode("utf8")
        require(re.findall(r"Ran (\d+) tests?",log)==[str(n)] and log.strip().endswith("OK"),
                "Test log drift")
        counts[name]=n
    selection=f6.obj(data["selected-preparation.json"])
    require(selection["selection"]["prepared_groups"]==64
            and selection["selection"]["validation_raw_membership_count"]==228
            and selection["historical_forward_performed"] is False
            and selection["production_optimizer_returns"]==0
            and selection["validation_encoding"]==selection["validation_scoring"]==selection["test_scoring"]=="NOT_RUN",
            "Selected preparation scope drift")
    failed=f4.read_bundle(cross_host,size=745,
        zip_sha="74f228093ee9290e46b20fd2c65c2f49057a2b2547c186c2144776bb0cfc240a",
        members={"comparison.json":"9e0187cf0197ded04226c63d304701ed83bee6b3ac7368f78070f0bbf10b53d5"})["comparison.json"]
    drift=f6.obj(failed)
    require(drift["candidate_cross_job_status"]=="DRIFT_DETECTED"
            and len(drift["candidate_members"])==10 and sum(drift["candidate_members"].values())==3
            and all(not m["same_hardware_record"] for m in drift["matrix"]),"Cross-host failure scope drift")
    return {"schema":"sagallm-f12-hosted-evidence-v1","run":RUN,"job":JOB,"artifact":ARTIFACT,
            "zip_sha256":ZIP_SHA,"test_counts":counts,"totals":totals,"platform_sha256":PLATFORM,
            "platform_observation":p,"selected_preparation":selection,
            "same_host_replay":"EXACT_MATCH","cross_host_replay":"DRIFT_DETECTED",
            "cross_host_artifact":16383524605,"full_platform_lock":"NOT_ESTABLISHED",
            "real_training":False,"training_admission":"NOT_AUTHORIZED"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","cross-host","output"):parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    result=build(a.archive,a.cross_host)
    with a.output.open("xb") as f:f.write(f6.serialized(result))
    print("Verified f11: 46 tests, 768 recorded synthetic updates; cross-host failure retained")

if __name__=="__main__":
    main()
