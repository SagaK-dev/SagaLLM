"""Verify hosted f4 artifact before offline dependency replay.

This module's extraction command uses only the standard library and checks
all five exact member digests before writing anything. No training grant.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import zipfile

RUN=48252396164
JOB=148125752794
ARTIFACT=16259381542
HEAD="eb08468843d156f495cd888138ff45dc64cf5e5b"
SIZE=7397
ZIP_SHA="bd1beaebe4b5c5aaf56d4e149c1b6f1e4a179e3c14ca481da58b46fae9977b84"
MEMBERS={
    "curriculum-final-preflight.json":"5ae528f87623b9b3974aa1c4c8d2ac3161dbbd2549ec3b3766b6a19abd85fab9",
    "installed.txt":"3adde4cdd58d4ed30385622c69d23ac2b10a85eca4aced3026485405086b32bb",
    "platform-observed.txt":"40a43b1e2dc6a41dafa920a1b64f2d7ac994405f187214e17ca8ecc5a30e9271",
    "requirements.lock":"3e2af7fe9e0d2b3a254ab547f67b9ef990804f84c112ca581fe0cbfa52774d09",
    "wheels.json":"1f4f4305f0b7aacc6816c75161ba4eeed05a46c36cddddeb05e27cf750fe43c3",
}
PARENT_SHA="9802e848f0abea9979623f461b5e63cd7aed838acd087d06b20d747db1e2a0fc"

def require(ok,msg):
    if not ok:raise ValueError(msg)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def read_bundle(path, *, size=SIZE, zip_sha=ZIP_SHA, members=MEMBERS):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size==size,
            "f4 archive size/path drift")
    with path.open("rb") as f:raw=f.read(size+1)
    require(len(raw)==size and digest(raw)==zip_sha,"f4 archive digest drift")
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(len(z.namelist())==len(members) and set(z.namelist())==set(members),
                "f4 archive member set drift")
        result={}
        for name,sha in members.items():
            i=z.getinfo(name)
            require(not i.is_dir() and not i.flag_bits&1 and 0<i.file_size<=1024*1024,
                    "f4 member bounds")
            data=z.read(i)
            require(digest(data)==sha,"f4 member digest drift: "+name)
            result[name]=data
    return result

def extract(path,output):
    data=read_bundle(path)
    # Only known safe filenames and exact pinned bytes.
    output=Path(output)
    output.mkdir()
    for name,raw in data.items():
        with (output/name).open("xb") as f:f.write(raw)
    lines=data["requirements.lock"].decode("ascii").splitlines()
    torch_line=[x for x in lines if x.startswith("torch==")]
    require(len(lines)==30 and len(torch_line)==1
            and torch_line[0].startswith("torch==2.15.0+cpu --hash=sha256:"),
            "Unexpected archived wheel lock scope")
    require(all(re.fullmatch(r"[a-z0-9-]+==[A-Za-z0-9.+!_-]+ --hash=sha256:[0-9a-f]{64}",x)
                for x in lines),"Unexpected lock syntax")
    (output/"torch.lock").write_text(torch_line[0]+"\n")
    (output/"pypi.lock").write_text("\n".join(x for x in lines if x not in torch_line)+"\n")

def compare(archive, fresh, platform_file):
    old=json.loads(read_bundle(archive)["curriculum-final-preflight.json"])
    fresh=json.loads(Path(fresh).read_bytes())
    for r in (old,fresh):
        p=r["parent"]
        require(r["schema"]=="sagallm-curriculum-final-preflight-v1"
                and r["training_admission"]=="NOT_AUTHORIZED" and r["training_performed"] is False
                and p["checkpoint_sha256"]==PARENT_SHA and p["checkpoint_step"]==50
                and p["parameter_count"]==1722048 and p["config"]["max_position_embeddings"]==384
                and p["checkpoint_deserialized_weights_only"] is True
                and p["optimizer_restored"] is False and p["rng_restored"] is False
                and p["forward_performed"] is False and p["training_performed"] is False
                and r["evaluation_proposal"]["evaluation_scoring"]=="NOT_RUN"
                and r["review"]["human_approval"]=="NOT_ESTABLISHED"
                and r["production_adapter"]["training_admission"]=="NOT_AUTHORIZED",
                "f4 evidence scope drift")
        require(r["environment"]["wheel_lock_sha256"]==MEMBERS["requirements.lock"]
                and r["environment"]["wheel_manifest_sha256"]==MEMBERS["wheels.json"],
                "Pinned environment wheel evidence drift")
    for k in ("parent","evaluation_proposal","review","production_adapter","source_admission"):
        require(old[k]==fresh[k],"Independent f4 reinspection drift: "+k)
    require(old["environment"]["installed"]==fresh["environment"]["installed"],
            "Installed distribution metadata drift")
    return {"schema":"sagallm-curriculum-f5-evidence-v1",
            "source":{"run_id":RUN,"job_id":JOB,"artifact_id":ARTIFACT,"head":HEAD,
                      "zip_sha256":ZIP_SHA,"members":MEMBERS},
            "parent":fresh["parent"],"evaluation_proposal_sha256":fresh["evaluation_proposal"]["proposal_sha256"],
            "wheel_lock_sha256":MEMBERS["requirements.lock"],
            "wheel_count":fresh["environment"]["installed"]["locked_distributions"],
            "same_observed_runtime":old["environment"]["observed"]==fresh["environment"]["observed"],
            "same_platform_record":digest(Path(platform_file).read_bytes())==MEMBERS["platform-observed.txt"],
            "platform_lock":"NOT_ESTABLISHED","human_approval":"NOT_ESTABLISHED",
            "training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("extract")
    a.add_argument("--archive",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    a=sub.add_parser("compare")
    for n in ("archive","fresh","platform-file","output"):
        a.add_argument("--"+n,type=Path,required=True)
    args=p.parse_args()
    if args.mode=="extract":
        extract(args.archive,args.output)
    else:
        obj=compare(args.archive,args.fresh,args.platform_file)
        with args.output.open("x") as f:json.dump(obj,f,sort_keys=True,indent=2);f.write("\n")
        print("Pinned parent and proposal reinspection matched; training NOT_AUTHORIZED")

if __name__=="__main__":
    main()
