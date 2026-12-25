"""Strictly compare a reported Intel synthetic shape replay with the pinned #152 AMD run.

The archived artifact digest is a trusted expected value. Candidate evidence
must come from the reviewed workflow and its independently checked artifact
digest; a self-reported JSON file is not a hardware attestation. This module
never deserializes a checkpoint, accepts a corpus, or authorizes real training.
"""
import argparse
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import zipfile

from scripts.audit_curriculum_f5_evidence import MEMBERS, ZIP_SHA as F4_ZIP_SHA, read_bundle

BASE_ARTIFACT = 17841778175
BASE_RUN = 51769612105
BASE_HEAD = "143c0c00269deb81efd158c1375a1acd2f109f99"
BASE_SIZE = 41525
BASE_SHA = "76fabe2e169b45ee15f720d698b88ca7e41c51802ec36f8e430062e6d3b7c23d"
F4_ARTIFACT = 16259381542
SEEDS = (17, 29, 43)
PROFILES = ("fp32", "fp64_sqrt", "fp64_sqrt_direct")
NAMES = tuple(f"{profile}-{seed}" for profile in PROFILES for seed in SEEDS)
FIELDS = ("step", "group", "loss", "gradient", "weights", "moments")
PINS = ("weights", "moments", "rng")
CONFIG = {"vocab_size": 2048, "hidden_size": 192, "num_layers": 4, "num_heads": 4,
          "num_kv_heads": 2, "intermediate_size": 384, "max_position_embeddings": 384,
          "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True}
RUNTIME = {"python": "3.11.18", "implementation": "CPython", "torch": "2.15.0+cpu",
           "tokenizers": "0.23.3", "platform": "Linux", "machine": "x86_64", "byteorder": "little",
           "torch_threads": 1, "torch_interop_threads": 1, "omp_num_threads": "2",
           "mkl_num_threads": "2", "pythonhashseed": "0", "deterministic_algorithms": True,
           "deterministic_warn_only": False, "float32_matmul_precision": "highest",
           "default_dtype": "torch.float32", "mkldnn_enabled": False}
FILE_NAMES = {"shape-resume.json", *(name + ".jsonl" for name in NAMES)}
LIMIT = 256 * 1024
CPU_KEYS = ("vendor_id", "cpu family", "model", "model name", "stepping")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def parse(raw):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, f"Duplicate JSON key: {k}")
            result[k] = v
        return result
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def bounded(path, limit=LIMIT):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        s = os.fstat(handle.fileno())
        require(stat.S_ISREG(s.st_mode) and 0 < s.st_size <= limit, "Invalid evidence file")
        raw = handle.read(limit + 1)
        require(len(raw) == s.st_size, "Evidence file size drift")
    return raw


def pinned_baseline(path):
    raw = bounded(path, BASE_SIZE)
    require(len(raw) == BASE_SIZE and digest(raw) == BASE_SHA, "Pinned #152 archive digest/size drift")
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(len(z.namelist()) == len(FILE_NAMES) and set(z.namelist()) == FILE_NAMES,
                "Baseline members missing, extra or duplicated")
        result = {}
        for name in FILE_NAMES:
            info = z.getinfo(name)
            require(not info.is_dir() and not info.flag_bits & 1 and 0 < info.file_size <= LIMIT,
                    "Invalid baseline member")
            result[name] = z.read(info)
        return result


def folder_bundle(path):
    path = Path(path)
    require(path.is_dir() and not path.is_symlink()
            and {p.name for p in path.iterdir()} == FILE_NAMES, "Candidate member set drift")
    return {name: bounded(path / name) for name in FILE_NAMES}


def probe_cpu():
    """Observe all exposed Linux logical CPUs; only homogeneous Intel AVX2 qualifies."""
    fields = []
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        for block in Path("/proc/cpuinfo").read_text().strip().split("\n\n"):
            record = dict((k.strip(), v.strip()) for line in block.splitlines()
                          for k, sep, v in [line.partition(":")] if sep)
            if "processor" in record:
                fields.append({k: record.get(k) for k in CPU_KEYS} |
                              {"avx2": "avx2" in record.get("flags", "").split()})
    identity = fields[0] if fields else {}
    homogeneous = bool(fields) and all(f == identity for f in fields)
    eligible = homogeneous and all(isinstance(identity.get(k), str) and identity[k] for k in CPU_KEYS)
    eligible = bool(eligible and identity["vendor_id"] == "GenuineIntel" and identity["avx2"])
    return {"schema": "sagallm-intel-probe-v1", "scope": "SYNTHETIC_ONLY",
            "training_admission": "NOT_AUTHORIZED", "platform": platform.system(),
            "architecture": platform.machine(), "logical_cpus": len(fields),
            "homogeneous": homogeneous, "cpu": identity,
            "status": "ELIGIBLE" if eligible else "NOT_RUN",
            "reason": "Intel AVX2 observed" if eligible else "Eligible Intel AVX2 CPU not observed"}


def capture_wheels(archive, wheelhouse, lock, manifest, identity):
    """Recheck actual installed distributions and wheel bytes inside the pinned venv."""
    from scripts.audit_curriculum_wheel_lock import inventory, lock_text, verify_installed

    data = read_bundle(archive)
    require(bounded(lock) == data["requirements.lock"] and bounded(manifest) == data["wheels.json"],
            "Replay lock/manifest bytes differ from the archived source")
    entries = inventory(wheelhouse)
    require(lock_text(entries).encode("utf-8") == data["requirements.lock"]
            and parse(data["wheels.json"])["wheels"] == entries, "Installed wheelhouse drift")
    observed = verify_installed(entries)
    require(observed["locked_distributions"] == 30, "Pinned wheel count drift")
    preflight = parse(bounded(identity))
    require(preflight == probe_cpu() and preflight["status"] == "ELIGIBLE",
            "CPU changed between preflight and wheel verification")
    return {"schema": "sagallm-shape-wheel-evidence-v1", "scope": "SYNTHETIC_ONLY",
            "training_admission": "NOT_AUTHORIZED", "archive_id": F4_ARTIFACT,
            "archive_sha256": F4_ZIP_SHA, "lock_sha256": MEMBERS["requirements.lock"],
            "manifest_sha256": MEMBERS["wheels.json"], "verified_distributions": observed,
            "identity_sha256": digest(bounded(identity))}


def validate_bundle(files, vendor):
    require(set(files) == FILE_NAMES, "Unexpected shape evidence file set")
    report = parse(files["shape-resume.json"])
    exact = {"schema": "synthetic-adamw-shape-v1", "scope": "SYNTHETIC_ONLY",
             "training_admission": "NOT_AUTHORIZED", "real_training": False,
             "independent_benchmark": "NOT_RUN", "cross_host_parity": "NOT_ESTABLISHED",
             "MKL_CBWR": "COMPATIBLE", "parameter_count": 1722048, "config": CONFIG,
             "steps": 32, "split": 17, "seeds": list(SEEDS), "pool": 8,
             "batch": 4, "length": 64, "wide_direct_exact": True, "timing": "NOT_RUN",
             "runtime": RUNTIME}
    require(set(report) == set(exact) | {"hardware", "results"}
            and all(canonical(report[k]) == canonical(v) for k, v in exact.items()),
            "Shape scope, runtime or schedule drift")
    hw = report["hardware"]
    require(hw.get("architecture") == "x86_64" and hw.get("cpu_capability") == "AVX2"
            and isinstance(hw.get("torch_build"), str) and isinstance(hw.get("torch_parallel"), str)
            and hw["cpu"].get("vendor_id") == vendor
            and all(isinstance(hw["cpu"].get(k), str) and hw["cpu"][k] for k in CPU_KEYS)
            and "avx2" in hw["cpu"]["flags"].split(), "Shape CPU identity/dispatch drift")
    require(set(report["results"]) == set(NAMES), "Missing or extra shape profile/seed")
    traces = {}
    for name in NAMES:
        raw = files[name + ".jsonl"]
        result = report["results"][name]
        pin = digest(raw)
        require(set(result) == {"continuous_sha256", "resumed_sha256", "boundary", "restored", "final"}
                and pin == result["continuous_sha256"] == result["resumed_sha256"],
                f"Trace hash or resume receipt drift: {name}")
        require(result["boundary"] == result["restored"]
                and all(set(result[k]) == set(PINS) and all(is_sha(v) for v in result[k].values())
                        for k in ("boundary", "restored", "final")), f"Invalid restart pins: {name}")
        rows = []
        for i, line in enumerate(raw.splitlines(keepends=True), 1):
            item = parse(line)
            require(set(item) == set(FIELDS) and line == canonical(item) + b"\n"
                    and type(item["step"]) is int and item["step"] == i
                    and type(item["group"]) is int and 0 <= item["group"] < 8
                    and (i > 8 or item["group"] == i - 1)
                    and type(item["loss"]) is float and math.isfinite(item["loss"])
                    and all(is_sha(item[k]) for k in ("gradient", "weights", "moments")),
                    f"Invalid canonical trace row: {name} step {i}")
            rows.append(item)
        require(len(rows) == 32, f"Trace update count drift: {name}")
        require(all(result["boundary"][k] == rows[16][k] and result["final"][k] == rows[-1][k]
                    for k in ("weights", "moments")), f"Boundary/final hashes not bound to trace: {name}")
        traces[name] = rows
    for seed in SEEDS:
        ref, direct = f"fp64_sqrt-{seed}", f"fp64_sqrt_direct-{seed}"
        require(files[ref + ".jsonl"] == files[direct + ".jsonl"]
                and report["results"][ref] == report["results"][direct],
                f"Direct/reference wide parity drift: {seed}")
    return report, traces


def validate_provenance(identity_raw, receipt_raw, candidate):
    identity, receipt = parse(identity_raw), parse(receipt_raw)
    cpu = candidate["hardware"]["cpu"]
    require(identity["schema"] == "sagallm-intel-probe-v1"
            and identity["scope"] == "SYNTHETIC_ONLY" and identity["training_admission"] == "NOT_AUTHORIZED"
            and identity["status"] == "ELIGIBLE" and identity["platform"] == "Linux"
            and identity["architecture"] == "x86_64" and identity["homogeneous"] is True
            and type(identity["logical_cpus"]) is int and identity["logical_cpus"] > 0
            and identity["cpu"]["avx2"] is True and all(identity["cpu"][k] == cpu[k] for k in CPU_KEYS),
            "Eligible live CPU identity not bound to report")
    expected = {"schema": "sagallm-shape-wheel-evidence-v1", "scope": "SYNTHETIC_ONLY",
                "training_admission": "NOT_AUTHORIZED", "archive_id": F4_ARTIFACT,
                "archive_sha256": F4_ZIP_SHA, "lock_sha256": MEMBERS["requirements.lock"],
                "manifest_sha256": MEMBERS["wheels.json"], "identity_sha256": digest(identity_raw)}
    require(set(receipt) == set(expected) | {"verified_distributions"}
            and all(receipt[k] == v for k, v in expected.items()), "Pinned wheel evidence drift")
    distributions = receipt["verified_distributions"]
    require(set(distributions) == {"locked_distributions", "bootstrap_exceptions"}
            and type(distributions["locked_distributions"]) is int
            and distributions["locked_distributions"] == 30
            and isinstance(distributions["bootstrap_exceptions"], dict)
            and set(distributions["bootstrap_exceptions"]) <= {"pip", "setuptools"},
            "Installed distribution evidence drift")


def compare(baseline, candidate, identity, receipt):
    amd, a = validate_bundle(baseline, "AuthenticAMD")
    intel, b = validate_bundle(candidate, "GenuineIntel")
    require(amd["hardware"]["torch_build"] == intel["hardware"]["torch_build"],
            "Torch build drift")
    validate_provenance(identity, receipt, intel)
    results = {}
    for profile in PROFILES:
        counts = {k: 0 for k in FIELDS}
        first = {}
        exact_traces = 0
        exact_pins = 0
        for seed in SEEDS:
            name = f"{profile}-{seed}"
            for x, y in zip(a[name], b[name]):
                for k in FIELDS:
                    if canonical(x[k]) == canonical(y[k]):
                        counts[k] += 1
                    else:
                        first.setdefault(str(seed), {}).setdefault(k, x["step"])
            exact_traces += baseline[name + ".jsonl"] == candidate[name + ".jsonl"]
            exact_pins += amd["results"][name] == intel["results"][name]
        results[profile] = {"matches": counts, "first_difference_by_seed": first,
                            "exact_trace_files": exact_traces, "exact_restart_receipts": exact_pins}
    wide_ok = all(results[p]["exact_trace_files"] == results[p]["exact_restart_receipts"] == 3
                  and all(v == 96 for v in results[p]["matches"].values())
                  for p in PROFILES[1:])
    return {"schema": "sagallm-shape-cross-vendor-v1", "scope": "SYNTHETIC_ONLY",
            "status": "PASS_OBSERVED_PAIR" if wide_ok else "FAIL_EXACT_MISMATCH",
            "baseline": {"artifact_id": BASE_ARTIFACT, "run_id": BASE_RUN, "head": BASE_HEAD,
                         "zip_sha256": BASE_SHA, "cpu": amd["hardware"]["cpu"]["model name"]},
            "candidate_cpu": intel["hardware"]["cpu"]["model name"],
            "candidate_receipt_sha256": digest(receipt),
            "candidate_files_sha256": {k: digest(v) for k, v in sorted(candidate.items())},
            "results": results, "updates_per_profile": 96,
            "arbitrary_cpu_parity": "NOT_ESTABLISHED", "fixed_host_admission": "NOT_ESTABLISHED",
            "independent_benchmark": "NOT_RUN", "training_admission": "NOT_AUTHORIZED"}


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--output", required=True, type=Path)
    capture = sub.add_parser("capture")
    for arg in ("archive", "wheelhouse", "lock", "manifest", "identity", "output"):
        capture.add_argument("--" + arg, required=True, type=Path)
    verify = sub.add_parser("baseline")
    verify.add_argument("--archive", required=True, type=Path)
    compare_p = sub.add_parser("compare")
    for arg in ("baseline", "candidate", "identity", "wheel-evidence", "output"):
        compare_p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    if a.command == "probe":
        value = probe_cpu()
        write(a.output, value)
        print(value["status"])
    elif a.command == "capture":
        write(a.output, capture_wheels(a.archive, a.wheelhouse, a.lock, a.manifest, a.identity))
    elif a.command == "baseline":
        validate_bundle(pinned_baseline(a.archive), "AuthenticAMD")
        print("Pinned #152 baseline verified")
    else:
        value = compare(pinned_baseline(a.baseline), folder_bundle(a.candidate),
                        bounded(a.identity), bounded(a.wheel_evidence))
        write(a.output, value)
        print(value["status"])
        if value["status"] != "PASS_OBSERVED_PAIR":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
