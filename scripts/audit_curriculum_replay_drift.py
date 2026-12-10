"""Localize the failed cross-run replay without relaxing f6's acceptance gate."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

from scripts import audit_curriculum_f6 as f6

SIZE=304681
ZIP_SHA="f1fdecb00d96791afae20b7dc0c52cf3c6dac94a0c7ee6a3d861ddc3682814ee"
ARTIFACT=16378175132
RUN=48496377534
JOB=148979554198

def diagnostic(path):
    path=Path(path)
    f6.require(path.is_file() and not path.is_symlink() and path.stat().st_size==SIZE,
               "Diagnostic archive size/path drift")
    with path.open("rb") as handle:
        raw=handle.read(SIZE+1)
    f6.require(f6.digest(raw)==ZIP_SHA,"Diagnostic archive digest drift")
    with zipfile.ZipFile(BytesIO(raw)) as z:
        names=z.namelist()
        expected=set(f6.MEMBERS)|{"f6-audit.json","archived-rehearsal-audit.json"}
        f6.require(len(names)==len(expected) and set(names)==expected,"Diagnostic member set drift")
        result={}
        for n in names:
            info=z.getinfo(n)
            f6.require(not info.is_dir() and not info.flag_bits&1 and 0<info.file_size<=1024*1024,
                       "Diagnostic member bounds")
            result[n]=z.read(info)
    return result

def compare(old,new):
    a=f6.obj(old["synthetic-rehearsal.json"])
    b=f6.obj(new["synthetic-rehearsal.json"])
    f6.require(a["synthetic_optimizer_returns"]==b["synthetic_optimizer_returns"]==384,
               "Synthetic count drift")
    f6.require([r["seed"] for r in a["runs"]]==[r["seed"] for r in b["runs"]]==list(f6.SEEDS),
               "Seed coverage drift")
    rows=[]
    for old_run,new_run in zip(a["runs"],b["runs"]):
        s=old_run["seed"]; prefix=f"synthetic-traces/{s}"
        binding=prefix+"-binding.json"
        f6.require(old[binding]==new[binding],"Contract/profile mismatch")
        p=f6.obj(old[binding])
        for data,run in ((old,old_run),(new,new_run)):
            f6.require(data[prefix+"-a.jsonl"]==data[prefix+"-b.jsonl"],"Within-run repeat drift")
            f6.audit_trace(data[prefix+"-a.jsonl"],p,run)
        x,y=[[json.loads(l) for l in data[prefix+"-a.jsonl"].splitlines()]
             for data in (old,new)]
        first=None
        counts={"intent":0,"backward_numeric":0,"model_state":0,"optimizer_state":0}
        max_loss=max_clip=0.0
        for i,(u,v) in enumerate(zip(x,y)):
            f6.require(u["kind"]==v["kind"],"Event kind drift")
            kind=u["kind"]; l,r=u["payload"],v["payload"]
            if first is None and l!=r:
                first={"seq":i,"kind":kind,"changed_fields":sorted(k for k in l if l[k]!=r[k])}
            if kind=="intent":
                counts["intent"]+=int(l!=r)
            elif kind=="backward":
                dl=abs(l["loss"]-r["loss"]); dc=abs(l["clip_norm"]-r["clip_norm"])
                counts["backward_numeric"]+=int(dl!=0 or dc!=0)
                max_loss=max(max_loss,dl);max_clip=max(max_clip,dc)
            elif kind=="optimizer_returned":
                counts["model_state"]+=int(l["model_state_sha256"]!=r["model_state_sha256"])
                counts["optimizer_state"]+=int(l["optimizer_state_sha256"]!=r["optimizer_state_sha256"])
        rows.append({"seed":s,"first_payload_difference":first,"differing_updates":counts,
                     "max_abs_backward_loss_delta":max_loss,"max_abs_clip_norm_delta":max_clip,
                     "old_selected_update":old_run["selected"]["update"],
                     "new_selected_update":new_run["selected"]["update"],
                     "final_check_loss_delta":new_run["synthetic_final_check_loss"]-old_run["synthetic_final_check_loss"]})
    report=f6.obj(new["f6-audit.json"])
    f6.require(report["fresh_hosted_comparison"]["status"]=="DRIFT_DETECTED"
               and all(r["first_payload_difference"] is not None for r in rows),"Unexpected diagnostic scope")
    return {"schema":"sagallm-curriculum-replay-drift-v1","source_run":RUN,"source_job":JOB,
            "source_artifact":ARTIFACT,"source_zip_sha256":ZIP_SHA,
            "same_platform_record":old["platform-observed.txt"]==new["platform-observed.txt"],
            "same_installed_record":old["installed.txt"]==new["installed.txt"],
            "same_parent_report":old["fresh-preflight.json"]==new["fresh-preflight.json"],
            "runs":rows,"status":"DRIFT_DETECTED","root_cause":"NOT_ESTABLISHED",
            "cross_run_bitwise_reproducibility":"FAILED","training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("original","diagnostic","output"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    result=compare(f6.archive(a.original),diagnostic(a.diagnostic))
    with a.output.open("xb") as out:out.write(f6.serialized(result))
    print("Cross-run drift confirmed; f6 remains failed")
if __name__=="__main__":main()
