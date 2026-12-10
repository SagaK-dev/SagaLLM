"""Measured Linux/venv runtime candidate; not an attestation or OS image.

Run the observation in a fresh interpreter using the same pinned venv.
No training, dataset, checkpoint or grant is used by this measurement.
"""
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import stat
import sys

from .exposure_trace import canonical,digest,require

SCHEMA="sagallm-linux-runtime-measurement-v1"
MAX_FILE=2*1024**3
MAX_TOTAL=8*1024**3
MAX_FILES=200000


def file_record(path):
    path=Path(path)
    require(path.is_file(),"Missing runtime file")
    h=hashlib.sha256()
    with path.open("rb") as f:
        before=os.fstat(f.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_size<=MAX_FILE,"Runtime file bound")
        size=0
        for block in iter(lambda:f.read(1024*1024),b""):
            size+=len(block)
            require(size<=MAX_FILE,"Runtime file bound")
            h.update(block)
        after=os.fstat(f.fileno())
    require(size==before.st_size==after.st_size
            and before.st_mtime_ns==after.st_mtime_ns
            and before.st_ino==after.st_ino,"Runtime file changed while measuring")
    return {"size":size,"sha256":h.hexdigest()}


def installed_files():
    prefix=Path(sys.prefix).resolve()
    require(sys.prefix!=sys.base_prefix,"Use a dedicated virtual environment")
    records={}
    total=0
    distributions=[]
    for dist in metadata.distributions():
        name=dist.metadata["Name"]
        require(name and dist.files is not None,"Distribution lacks installed file inventory")
        distributions.append([name.lower(),dist.version])
        for item in dist.files:
            p=Path(dist.locate_file(item))
            if p.suffix==".pyc" or "__pycache__" in p.parts:
                continue
            resolved=p.resolve()
            require(resolved.is_relative_to(prefix) and not p.is_symlink(),
                    "Installed file escapes virtual environment")
            relative=resolved.relative_to(prefix).as_posix()
            if relative not in records:
                record=file_record(resolved)
                total+=record["size"]
                records[relative]=record
                require(len(records)<=MAX_FILES and total<=MAX_TOTAL,"Installed inventory bound")
    require(len({n for n,_ in distributions})==len(distributions) and records,
            "Duplicate or empty installed distributions")
    return {"distributions":sorted(distributions),"files":len(records),"bytes":total,
            "inventory_sha256":digest(canonical(records))}


def mapped_executables():
    records={}
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)!=6 or "x" not in parts[1] or not parts[5].startswith("/"):
            continue
        name=parts[5]
        require(not name.endswith(" (deleted)"),"Deleted mapped executable")
        p=Path(name).resolve()
        if str(p) not in records:
            records[str(p)]=file_record(p)
    require(records and len(records)<=1024,"Mapped executable coverage")
    return records


def observe():
    require(platform.system()=="Linux","Linux runtime required")
    import torch
    import tokenizers
    from .curriculum_production_runtime import hardware_record
    # The probe runs in a fresh interpreter; its settings do not modify
    # the parent process that later verifies the approved candidate.
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    executable=Path(sys.executable).resolve()
    openssl=shutil.which("openssl")
    require(openssl is not None,"OpenSSL unavailable")
    cpu_microcode=sorted(set(line.split(":",1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("microcode") and ":" in line))
    require(cpu_microcode,"CPU microcode not observable")
    return {"schema":SCHEMA,"scope":"OBSERVED_NOT_APPROVED",
            "python_version":sys.version,"python_executable":file_record(executable),
            "openssl_executable":file_record(Path(openssl).resolve()),
            "os_release":file_record(Path("/etc/os-release").resolve()),
            "kernel":list(platform.uname())[:1]+[platform.release(),platform.version(),platform.machine()],
            "libc":list(platform.libc_ver()),"cpu_microcode":cpu_microcode,
            "hardware":hardware_record(),"installed":installed_files(),
            "mapped_executables":mapped_executables(),
            "tokenizers_version":tokenizers.__version__,
            "full_platform_lock":"NOT_ESTABLISHED","training_admission":"NOT_AUTHORIZED"}


def verify_fresh(expected_sha256):
    import json
    import subprocess
    from .exposure_trace import is_sha
    require(is_sha(expected_sha256),"Invalid approved platform pin")
    raw=subprocess.check_output([sys.executable,"-m","sagallm.curriculum_platform_lock"],timeout=180)
    require(len(raw)<=1024*1024,"Platform probe output bound")
    record=json.loads(raw)
    require(canonical(record)+b"\n"==raw and digest(canonical(record))==expected_sha256,
            "Approved platform measurement drift")
    return record


if __name__=="__main__":
    sys.stdout.buffer.write(canonical(observe())+b"\n")
