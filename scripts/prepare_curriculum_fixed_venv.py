"""Build a dedicated offline candidate venv from the exact f4 wheel archive lock.

No wheel download, source build, dataset, enrollment or training. Use a trusted
Linux host with a separately installed Python 3.11.18 interpreter.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts import audit_curriculum_f5_evidence as f4
from scripts import audit_curriculum_wheel_lock as wheels

def prepare(archive,wheelhouse,output):
    f4.require(sys.version_info[:3]==(3,11,18) and sys.platform=="linux",
               "Python 3.11.18 on Linux required")
    archive=Path(archive).absolute()
    wheelhouse=Path(wheelhouse).absolute()
    output=Path(output).absolute()
    data=f4.read_bundle(archive)
    entries=wheels.inventory(wheelhouse)
    import json
    actual=(json.dumps({"schema":"sagallm-prospective-wheel-lock-v1",
                        "wheels":entries,"scope":"RESOLVED_PLATFORM_WHEELS_NOT_APPROVED_ENVIRONMENT"},
                       sort_keys=True,indent=2)+"\n").encode()
    f4.require(wheels.lock_text(entries).encode()==data["requirements.lock"]
               and actual==data["wheels.json"],"Archived wheelhouse drift")
    output.mkdir(mode=0o700)
    pins=output/"pins"
    f4.extract(archive,pins)
    venv=output/"venv"
    subprocess.run([sys.executable,"-m","venv",str(venv)],check=True)
    py=str(venv/"bin/python")
    root=Path(__file__).resolve().parents[1]
    env={k:v for k,v in os.environ.items() if not k.startswith(("PIP_","PYTHON"))}
    env.update(PYTHONPATH=str(root/"src"),PYTHONNOUSERSITE="1",PYTHONHASHSEED="0",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_DYNAMIC="FALSE",MKL_DYNAMIC="FALSE",
               PIP_CONFIG_FILE=os.devnull,PIP_NO_INDEX="1",PIP_NO_INPUT="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1")
    subprocess.run([py,"-m","pip","install","--no-index","--no-deps","--require-hashes",
                    "--only-binary=:all:","--find-links",str(wheelhouse),"-r",str(pins/"requirements.lock")],
                   cwd=root,env=env,check=True)
    subprocess.run([py,"-m","pip","check"],cwd=root,env=env,check=True)
    subprocess.run([py,"-m","scripts.audit_curriculum_wheel_lock","--wheelhouse",str(wheelhouse),
                    "--lock",str(pins/"requirements.lock"),"--manifest",str(pins/"wheels.json"),
                    "--verify"],cwd=root,env=env,check=True)
    installed=subprocess.check_output([py,"-m","pip","freeze","--all"],cwd=root,env=env)
    f4.require(installed==data["installed.txt"],"Archived installed distribution listing drift")
    raw=subprocess.check_output([py,"-m","sagallm.curriculum_platform_lock"],cwd=root,env=env,timeout=180)
    f4.require(0<len(raw)<=1024*1024 and raw.endswith(b"\n"),"Platform report size/format")
    (output/"platform-candidate.json").write_bytes(raw)
    print("Observed platform candidate (not approved):",f4.digest(raw[:-1]))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","wheelhouse","output"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    prepare(a.archive,a.wheelhouse,a.output)

if __name__=="__main__":
    main()
