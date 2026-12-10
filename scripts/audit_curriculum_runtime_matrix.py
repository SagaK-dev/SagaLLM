"""Two-factor CPU diagnostic and separate-run synthetic candidate comparison.

Only internally generated tiny models are used. The old f6 bitwise gate
is not replaced. A matching candidate is a new bounded observation only.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from scripts import audit_curriculum_f6 as f6

MODES=("one-off","one-on","two-off","two-on")
FACTORS={"one-off":(1,False),"one-on":(1,True),"two-off":(2,False),"two-on":(2,True)}
KEYS=("loss","clip_norm","initial_model_sha256","before_clip_gradient_sha256",
      "after_clip_gradient_sha256","model_after_update_sha256","optimizer_after_update_sha256")
require=f6.require

def load_report(path):
    raw=Path(path).read_bytes()
    require(0<len(raw)<=1024*1024,"Invalid report size")
    return f6.obj(raw)

def validate_report(d,mode):
    n,m=FACTORS[mode]
    r=d["runtime"]
    require(d["schema"]=="sagallm-first-update-diagnostic-v1" and d["mode"]==mode
            and d["training_admission"]=="NOT_AUTHORIZED" and d["real_training"] is False
            and r["torch_threads"]==n and r["mkldnn_enabled"] is m
            and r["torch_interop_threads"]==1 and r["deterministic_algorithms"] is True
            and r["deterministic_warn_only"] is False
            and [v["seed"] for v in d["runs"]]==list(f6.SEEDS),"Diagnostic runtime scope drift")
    for row in d["runs"]:
        require(set(row)==set(KEYS)|{"seed"} and all(f6.is_sha(row[k]) for k in KEYS[2:])
                and f6.finite(row["loss"]) and f6.finite(row["clip_norm"]),"Invalid stage observation")
    return d

def changes(a,b):
    return [{"seed":x["seed"],"different_fields":[k for k in KEYS if x[k]!=y[k]]}
            for x,y in zip(a["runs"],b["runs"])]

def run(output):
    output=Path(output)
    output.mkdir()
    reports={}
    for mode in MODES:
        for rep in ("a","b"):
            p=output/f"{mode}-{rep}.json"
            subprocess.run([sys.executable,"-m","scripts.audit_curriculum_first_update",
                            "--mode",mode,"--output",str(p)],check=True)
            reports[mode,rep]=validate_report(load_report(p),mode)
    pairs=(("one-off","two-off","threads"),("one-on","two-on","threads"),
           ("one-off","one-on","mkldnn"),("two-off","two-on","mkldnn"))
    report={"schema":"sagallm-cpu-factorial-v1",
            "repeat_comparison":{m:changes(reports[m,"a"],reports[m,"b"]) for m in MODES},
            "factor_comparisons":[{"left":a,"right":b,"changed_factor":factor,
                                   "differences":changes(reports[a,"a"],reports[b,"a"])}
                                  for a,b,factor in pairs],
            "training_admission":"NOT_AUTHORIZED","root_cause":"NOT_ESTABLISHED"}
    (output/"matrix.json").write_bytes(f6.serialized(report))

def candidate(output):
    import torch
    from scripts import audit_curriculum_integrated_rehearsal as rehearsal
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    output=Path(output)
    report=rehearsal.build(output/"synthetic-traces")
    (output/"synthetic-rehearsal.json").write_bytes(f6.serialized(report))

def read_matrix(path):
    names={f"{m}-{r}.json" for m in MODES for r in ("a","b")}|{
        "matrix.json","synthetic-rehearsal.json"}
    for seed in f6.SEEDS:
        names|={f"synthetic-traces/{seed}-{r}.jsonl" for r in ("a","b")}
        names.add(f"synthetic-traces/{seed}-binding.json")
    # Only exact member names, bounded uncompressed bytes, no extraction.
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist())==len(names) and set(z.namelist())==names,
                "Unexpected matrix artifact members")
        data={}
        for name in names:
            i=z.getinfo(name)
            require(0<i.file_size<=1024*1024 and not i.flag_bits&1,"Matrix member bounds")
            data[name]=z.read(i)
    for m in MODES:
        for r in ("a","b"):
            validate_report(f6.obj(data[f"{m}-{r}.json"]),m)
    audit=f6.audit_archive(data)
    require(audit["totals"]["updates"]==384,"Candidate update count drift")
    for seed in f6.SEEDS:
        binding=f6.obj(data[f"synthetic-traces/{seed}-binding.json"])
        e=binding["profile"]["environment"]
        require(e["torch_threads"]==e["torch_interop_threads"]==1 and e["mkldnn_enabled"] is False,
                "Candidate environment drift")
    return data

def compare(left,right):
    a,b=read_matrix(left),read_matrix(right)
    matrix=[]
    for mode in MODES:
        x,y=[f6.obj(d[f"{mode}-a.json"]) for d in (a,b)]
        matrix.append({"mode":mode,"same_hardware_record":x["hardware"]==y["hardware"],
                       "cross_job_differences":changes(x,y),
                       "within_job_repeat_differences":[
                           changes(f6.obj(d[f"{mode}-a.json"]),f6.obj(d[f"{mode}-b.json"]))
                           for d in (a,b)]})
    names=[n for n in a if n=="synthetic-rehearsal.json" or n.startswith("synthetic-traces/")]
    matches={n:a[n]==b[n] for n in sorted(names)}
    return {"schema":"sagallm-cpu-factorial-comparison-v1",
            "candidate":"one intra-op, one inter-op, MKLDNN disabled",
            "matrix":matrix,"candidate_members":matches,
            "candidate_cross_job_status":"EXACT_MATCH" if all(matches.values()) else "DRIFT_DETECTED",
            "candidate_updates_per_job":384,
            "root_cause":"NOT_ESTABLISHED","cross_platform_reproducibility":"NOT_ESTABLISHED",
            "training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("run","candidate"):
        a=sub.add_parser(mode)
        a.add_argument("--output",type=Path,required=True)
    a=sub.add_parser("compare")
    for n in ("left","right","output"):a.add_argument("--"+n,type=Path,required=True)
    args=p.parse_args()
    if args.mode=="run":run(args.output)
    elif args.mode=="candidate":candidate(args.output)
    else:
        result=compare(args.left,args.right)
        with args.output.open("xb") as f:f.write(f6.serialized(result))
        print(result["candidate_cross_job_status"])
        if result["candidate_cross_job_status"]!="EXACT_MATCH":
            raise SystemExit("Candidate cross-job replay drift")
if __name__=="__main__":main()
