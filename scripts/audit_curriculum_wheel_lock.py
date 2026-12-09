"""Generate and verify a prospective, platform-specific offline wheel lock."""
import argparse
import email
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import zipfile

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def normalize(name):
    return re.sub(r"[-_.]+","-",name).lower()

def inventory(root):
    require(root.is_dir() and not root.is_symlink(),"Invalid wheelhouse")
    entries=[]
    seen=set()
    for p in sorted(root.iterdir()):
        require(p.is_file() and not p.is_symlink() and p.suffix==".whl"
                and 0<p.stat().st_size<=1024**3,"Unexpected wheelhouse member")
        with zipfile.ZipFile(p) as z:
            # A wheel can contain nested vendored dist-info directories.
            # Only the distribution metadata at the archive root is authoritative.
            names=[n for n in z.namelist() if n.count("/")==1 and n.endswith(".dist-info/METADATA")]
            require(len(names)==1 and 0<z.getinfo(names[0]).file_size<=2*1024*1024,
                    "Invalid root wheel metadata: "+p.name)
            m=email.message_from_bytes(z.read(names[0]))
            require(len(m.get_all("Name",[]))==len(m.get_all("Version",[]))==1,
                    "Missing or repeated wheel identity: "+p.name)
            # Wheel filename distribution and version precede the tags.
            parts=p.stem.split("-")
            require(len(parts) in (5,6) and names[0]==parts[0]+"-"+parts[1]+".dist-info/METADATA"
                    and normalize(m["Name"])==normalize(parts[0])
                    and m["Version"]==parts[1], "Wheel filename/metadata drift: "+p.name)
        name=normalize(m["Name"])
        version=m["Version"]
        require(re.fullmatch(r"[a-z0-9-]+",name) and re.fullmatch(r"[A-Za-z0-9.+!_-]+",version)
                and name not in seen,"Duplicate or invalid wheel identity")
        seen.add(name)
        entries.append({"name":name,"version":version,"filename":p.name,
                        "size":p.stat().st_size,"sha256":sha(p)})
    require(1<=len(entries)<=100,"Wheelhouse coverage")
    return sorted(entries,key=lambda x:x["name"])

def lock_text(entries):
    return "".join(f'{e["name"]}=={e["version"]} --hash=sha256:{e["sha256"]}\n' for e in entries)

def verify_installed(entries):
    expected={e["name"]:e["version"] for e in entries}
    observed={}
    for d in metadata.distributions():
        name=normalize(d.metadata["Name"])
        require(name not in observed,"Duplicate installed distribution")
        observed[name]=d.version
    require(all(observed.get(k)==v for k,v in expected.items())
            and not set(observed)-set(expected)-{"pip","setuptools"},
            "Installed distribution drift")
    return {"locked_distributions":len(expected),"bootstrap_exceptions":
            {k:v for k,v in observed.items() if k not in expected}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheelhouse",type=Path,required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    entries=inventory(a.wheelhouse)
    obj={"schema":"sagallm-prospective-wheel-lock-v1","wheels":entries,
         "scope":"RESOLVED_PLATFORM_WHEELS_NOT_APPROVED_ENVIRONMENT"}
    raw=(json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()
    if a.verify:
        require(a.manifest.read_bytes()==raw and a.lock.read_text()==lock_text(entries),
                "Wheel lock drift")
        print(json.dumps(verify_installed(entries),sort_keys=True))
    else:
        with a.lock.open("x") as f:f.write(lock_text(entries))
        with a.manifest.open("xb") as f:f.write(raw)

if __name__=="__main__":
    main()
