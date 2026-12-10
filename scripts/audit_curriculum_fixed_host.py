"""Two fresh synthetic rehearsal processes on one measured Linux host.

Observation only. A supplied expected pin restricts the host measurement;
it is not a production approval. No historic parent or real dataset.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts import audit_curriculum_f6 as f6
from sagallm.exposure_trace import canonical

require=f6.require

def probe(env):
    raw=subprocess.check_output([sys.executable,"-m","sagallm.curriculum_platform_lock"],
                                env=env,timeout=180)
    require(0<len(raw)<=1024*1024,"Platform probe size drift")
    value=json.loads(raw)
    require(canonical(value)+b"\n"==raw and value["scope"]=="OBSERVED_NOT_APPROVED"
            and value["training_admission"]=="NOT_AUTHORIZED","Platform probe scope drift")
    return raw,value,f6.digest(canonical(value))

def members(root):
    expected={"synthetic-rehearsal.json"}
    for seed in f6.SEEDS:
        expected|={f"synthetic-traces/{seed}-{rep}.jsonl" for rep in ("a","b")}
        expected.add(f"synthetic-traces/{seed}-binding.json")
    files={p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file()}
    require(set(files)==expected,"Synthetic evidence member drift")
    result={}
    for n,p in files.items():
        require(not p.is_symlink() and 0<p.stat().st_size<=1024*1024,"Synthetic member bound")
        result[n]=p.read_bytes()
    require(f6.audit_archive(result)["totals"]["updates"]==384,"Synthetic update count drift")
    return result

def run(output,expected_pin=None):
    require(expected_pin is None or f6.is_sha(expected_pin),"Invalid expected platform pin")
    output=Path(output)
    output.mkdir(mode=0o700)
    env=dict(os.environ,PYTHONHASHSEED="0",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OMP_DYNAMIC="FALSE",MKL_DYNAMIC="FALSE")
    reports=[]
    platform_pins=[]
    for rep in ("a","b"):
        raw,record,pin=probe(env)
        (output/f"platform-{rep}.json").write_bytes(raw)
        require(expected_pin is None or pin==expected_pin,"Requested fixed host measurement drift")
        platform_pins.append(pin)
        dest=output/rep
        dest.mkdir()
        subprocess.run([sys.executable,"-m","scripts.audit_curriculum_runtime_matrix",
                        "candidate","--output",str(dest)],env=env,check=True,timeout=300)
        reports.append(members(dest))
    final_raw,_,final_pin=probe(env)
    (output/"platform-after.json").write_bytes(final_raw)
    platform_pins.append(final_pin)
    matches={n:reports[0][n]==reports[1][n] for n in sorted(reports[0])}
    stable=len(set(platform_pins))==1
    status="EXACT_MATCH" if stable and all(matches.values()) else "DRIFT_DETECTED"
    result={"schema":"sagallm-fixed-host-rehearsal-v1","scope":"SINGLE_HOST_OBSERVATION_ONLY",
            "platform_measurement_sha256":platform_pins,"platform_stable":stable,
            "expected_platform_sha256":expected_pin,"member_matches":matches,
            "recorded_synthetic_optimizer_returns":768,"status":status,
            "cross_host_reproducibility":"NOT_ESTABLISHED","full_platform_lock":"NOT_ESTABLISHED",
            "training_admission":"NOT_AUTHORIZED"}
    (output/"comparison.json").write_bytes(f6.serialized(result))
    print(status,pin,"768 synthetic returns")
    if status!="EXACT_MATCH":raise SystemExit("Fixed host rehearsal drift")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expected-platform-sha256")
    a=p.parse_args()
    run(a.output,a.expected_platform_sha256)

if __name__=="__main__":main()
