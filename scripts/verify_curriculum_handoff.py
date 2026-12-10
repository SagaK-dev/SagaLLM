"""Offline verification of retained M2.7 originals. No model or torch import.

A successful check is evidence retention, never training authorization.
Use only original, unmodified archive bytes in the named input directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

PINS={
 "parent.zip":(14743051466,38142128,"b039250f6ebecb4f8631ba38050cf219eb41b53308ea8d0b13bb45f566477789"),
 "f4.zip":(16259381542,7397,"bd1beaebe4b5c5aaf56d4e149c1b6f1e4a179e3c14ca481da58b46fae9977b84"),
 "rehearsal.zip":(16259184406,298934,"9a5dd5501e32e4d4d46ee48469484dea80f8a199911d392ffb6e22d4fc26b04f"),
 "contracts.zip":(15970118410,127242,"31ef339fefbaf27e1fa6fb58967edc0b2f8b4e8cff507143d2c220dd6a4dbcbb"),
 "refinement.zip":(15288796645,4578,"3b4f173c8d0824856f54b55bc530880c20a66249b5471839329d2de869f1832e"),
 "provenance.zip":(15290548579,8364,"94523fbefc0e8e7c5fd84bf71de5b8e3af3ecff6092aad00d0c86bca724466d8"),
 "f11.zip":(16384609978,621870,"08d11bae909d56e83901af4b6770ef0dc6c707e375da48fffb4eee32eda443bb"),
 "f11-cross-host.zip":(16383524605,745,"74f228093ee9290e46b20fd2c65c2f49057a2b2547c186c2144776bb0cfc240a"),
 "f12.zip":(16405512684,636065,"ee4b6281efd2b99e5faab2f61012fc60d58f1ac3f1a056de42b55ac2744158f7"),
 "f12-legacy-drift.zip":(16405547222,304689,"dac276a7ff1715455076583d628ada84a39bf91de6361c552eb6eb3503881f80"),
 "f12-cross-match.zip":(16405353092,651,"a581c7d7b532fe08f9e13346c4f9d546f564197a0d17a5d2498aeea92248e34a"),
}
SOURCE="ef69aee5a736ada6007f2164d0bbc1edc5a85b49"
MAIN="fbb9dd2fc3286dd13d529b2755498573c6e11457"

def require(ok,msg):
    if not ok:raise ValueError(msg)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()

def verify(root):
    root=Path(root)
    records={}
    for name,(artifact,size,pin) in PINS.items():
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size==size,"Missing/size drift: "+name)
        with p.open("rb") as f:raw=f.read(size+1)
        require(len(raw)==size and digest(raw)==pin,"SHA-256 drift: "+name)
        records[name]={"artifact_id":artifact,"bytes":size,"sha256":pin}
    # Exact archive pins are the trust inputs. Do not deserialize checkpoints.
    with zipfile.ZipFile(root/"f12.zip") as z:
        shape=json.loads(z.read("production-shape/report.json"))
        trace=z.read("production-shape/updates.jsonl")
        require(digest(trace)==shape["journal"]["trace_sha256"],"Shape trace digest drift")
        events=[json.loads(line) for line in trace.splitlines()]
        prev="0"*64
        for i,event in enumerate(events):
            require(event["seq"]==i and event["prev_sha256"]==prev,"Shape trace order drift")
            prev=digest(canonical({k:v for k,v in event.items() if k!="event_sha256"}))
            require(prev==event["event_sha256"],"Shape trace chain drift")
        j=shape["journal"]
        require(len(events)==14 and j["tip_sha256"]==prev and j["optimizer_returns"]==4
                and [e["payload"]["optimizer_returns"] for e in events if e["kind"]=="optimizer_returned"]==[1,2,3,4]
                and shape["parameter_count"]==1722048 and shape["context"]==384
                and shape["historical_checkpoint_loaded"] is False and shape["real_training"] is False
                and shape["training_admission"]=="NOT_AUTHORIZED","Shape scope drift")
        fixed=json.loads(z.read("fixed-host/comparison.json"))
        require(fixed["status"]=="EXACT_MATCH" and fixed["recorded_synthetic_optimizer_returns"]==768
                and len(fixed["member_matches"])==10 and all(fixed["member_matches"].values())
                and fixed["platform_stable"] is True,"Fixed-host scope drift")
    with zipfile.ZipFile(root/"f12-legacy-drift.zip") as z:
        legacy=json.loads(z.read("f6-audit.json"))["fresh_hosted_comparison"]
        require(legacy["status"]=="DRIFT_DETECTED","Legacy failure missing")
    with zipfile.ZipFile(root/"f11-cross-host.zip") as z:
        failed=json.loads(z.read("comparison.json"))
        require(failed["candidate_cross_job_status"]=="DRIFT_DETECTED","Cross-host failure missing")
    with zipfile.ZipFile(root/"f12-cross-match.zip") as z:
        match=json.loads(z.read("comparison.json"))
        require(match["candidate_cross_job_status"]=="EXACT_MATCH","Cross-job observation missing")
    with zipfile.ZipFile(root/"provenance.zip") as z:
        review=json.loads(z.read("review-submission-template.json"))
        require(len(review["rights"])==24 and len(review["semantics"])==16
                and all(r["decision"]=="PENDING" for r in review["rights"]+review["semantics"]),
                "Original pending review scope drift")
    return {"schema":"sagallm-m2-7-handoff-retention-v1","source_head":SOURCE,"observed_main":MAIN,
            "archives":records,"retention":"VERIFIED_ORIGINAL_BYTES",
            "production_shape_updates":4,"fixed_host_synthetic_returns":768,
            "legacy_replay":"DRIFT_DETECTED","cross_job_history":"BOTH_MATCH_AND_DRIFT_OBSERVED",
            "rights_pending":24,"semantics_pending":16,"wheel_bytes_included":False,
            "approved_os_image_included":False,"human_approval":"NOT_ESTABLISHED",
            "production_optimizer_returns":0,"training_admission":"NOT_AUTHORIZED"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    result=verify(a.archives)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("11 exact original archives retained; training NOT_AUTHORIZED")

if __name__=="__main__":
    main()
