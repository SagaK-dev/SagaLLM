"""Recount four pinned synthetic f5/f6 archives without loading a model.

A successful archival audit preserves both known strict comparison failures
and the later matching run. It does not replace the f6 acceptance gate, infer
the historical cause, establish a benchmark, or authorize training.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

from scripts import audit_curriculum_f6 as f6

# GitHub Actions archive metadata independently observed 2026-12-25.
SOURCES = {
    "f5": {"run": 48253123919, "artifact": 16259184406, "head": f6.HEAD,
           "size": f6.SIZE, "sha256": f6.ZIP_SHA, "status": "REFERENCE"},
    "early_failure": {"run": 48496377534, "artifact": 16378175132,
                      "head": "0987ec4edc0520fbf6e1b3a9010823a87b1fd0b3", "size": 304681,
                      "sha256": "f1fdecb00d96791afae20b7dc0c52cf3c6dac94a0c7ee6a3d861ddc3682814ee",
                      "status": "DRIFT_DETECTED"},
    "later_failure": {"run": 48933600416, "artifact": 16598503055,
                      "head": "d28a7a89b184d828bf4e0fc8dcb13a75ec3ea39e", "size": 304693,
                      "sha256": "7580c3ca524c08e7b119acf0501d2ed911c5735376866aa548f2a4cb0c43d5a9",
                      "status": "DRIFT_DETECTED"},
    "later_match": {"run": 48935896264, "artifact": 16600565495,
                    "head": "bdd36bc96b967ecddc8086dd11556714fb4e596f", "size": 304674,
                    "sha256": "584ffd77f14a42d9c76ccf3968127e7a572d85c94890bcae72bbed742345d94c",
                    "status": "EXACT_MATCH"},
}
NAMES = set(f6.MEMBERS)
F6_NAMES = NAMES | {"f6-audit.json", "archived-rehearsal-audit.json"}
SYNTHETIC = sorted(n for n in NAMES if n == "synthetic-rehearsal.json" or n.startswith("synthetic-traces/"))
FIELDS = ("entry", "lr", "packed", "loss", "clip_norm", "model_state_sha256", "optimizer_state_sha256")
STAGES = {**{k: "intent" for k in FIELDS[:3]}, **{k: "backward_scalar" for k in FIELDS[3:5]},
          **{k: "optimizer_returned" for k in FIELDS[5:]}}
require = f6.require


def pinned_zip(path, source, names):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == source["size"],
            "Historical evidence path/size drift")
    with path.open("rb") as f:
        raw = f.read(source["size"] + 1)
    require(len(raw) == source["size"] and f6.digest(raw) == source["sha256"],
            "Historical evidence archive SHA-256 drift")
    with zipfile.ZipFile(BytesIO(raw)) as z:
        require(len(z.namelist()) == len(names) and set(z.namelist()) == names,
                "Historical archive member set drift")
        data = {}
        for name in names:
            item = z.getinfo(name)
            require(not item.is_dir() and not item.flag_bits & 1 and 0 < item.file_size <= 1024 * 1024,
                    "Historical member bounds")
            data[name] = z.read(item)
    return data


def updates(raw):
    """Caller must independently verify the original journal/hash chain first."""
    events = [json.loads(line) for line in raw.splitlines()]
    require(len(events) == 194, "Expected full 64-update journal")
    rows = []
    for i in range(1, 193, 3):
        intent, backward, returned = events[i:i+3]
        require((intent["kind"], backward["kind"], returned["kind"]) ==
                ("intent", "backward", "optimizer_returned"), "Unexpected event transition")
        rows.append({k: event["payload"][k] for event in (intent, backward, returned)
                     for k in FIELDS if k in event["payload"]})
    return rows


def compare_updates(left, right):
    require(len(left) == len(right) == 64, "Update count drift")
    require(all(set(row) == set(FIELDS) for row in left + right), "Recorded field set drift")
    counts = {k: 0 for k in FIELDS}
    first = {}
    for i, (a, b) in enumerate(zip(left, right), 1):
        for k in FIELDS:
            if f6.canonical(a[k]) == f6.canonical(b[k]):
                counts[k] += 1
            else:
                first.setdefault(k, i)
    if first:
        earliest = min(first.values())
        stages = list(dict.fromkeys(STAGES[k] for k in FIELDS if first.get(k) == earliest))
        first_observed = {"update": earliest, "stages": stages}
    else:
        first_observed = None
    return {"matches": counts, "first_difference": first, "first_observed_difference": first_observed,
            "max_abs_loss_difference": max(abs(x["loss"] - y["loss"]) for x, y in zip(left, right)),
            "max_abs_clip_difference": max(abs(x["clip_norm"] - y["clip_norm"]) for x, y in zip(left, right))}


def compare_archive(reference, other, source):
    a = f6.obj(reference["synthetic-rehearsal.json"])
    b = f6.obj(other["synthetic-rehearsal.json"])
    # Recompute the original strict comparison rather than treating a
    # successful hosted job or a similar scalar loss as an acceptance result.
    members = {name: reference[name] == other[name] for name in SYNTHETIC}
    status = "EXACT_MATCH" if all(members.values()) else "DRIFT_DETECTED"
    require(status == source["status"], "Historical strict comparison classification drift")
    archived = f6.obj(other["f6-audit.json"])
    require(archived["schema"] == "sagallm-curriculum-f6-audit-v1"
            and archived["training_admission"] == "NOT_AUTHORIZED"
            and archived["historical_training_verified"] is False
            and archived["real_curriculum_training"] is False
            and archived["independent_evaluation"] == "NOT_RUN"
            and archived["source"] == {"artifact_id": f6.ARTIFACT, "run_id": f6.RUN, "job_id": f6.JOB,
                                       "head": f6.HEAD, "zip_sha256": f6.ZIP_SHA, "members": f6.MEMBERS}
            and archived["fresh_hosted_comparison"] == {
                "cross_platform_reproducibility": "NOT_ESTABLISHED", "members": members, "status": status},
            "Archived comparison receipt drift")
    comparisons = {}
    for seed, a_run, b_run in zip(f6.SEEDS, a["runs"], b["runs"]):
        name = f"synthetic-traces/{seed}"
        ba, bb = [f6.obj(src[name + "-binding.json"])["profile"] for src in (reference, other)]
        ae, be = ba["environment"], bb["environment"]
        differences = {k: {"f5": ae[k], "candidate": be[k]}
                       for k in sorted(set(ae) | set(be)) if ae.get(k) != be.get(k)}
        result = compare_updates(updates(reference[name + "-a.jsonl"]), updates(other[name + "-a.jsonl"]))
        comparisons[str(seed)] = {**result, "environment_differences": differences,
                                  "initial_model_equal": a_run["initial_model_sha256"] == b_run["initial_model_sha256"],
                                  "initial_rng_equal": ba["rng"] == bb["rng"]}
    return {"source": source, "strict_status": status, "member_matches": members,
            "matching_synthetic_members": sum(members.values()),
            "recorded_platform_bytes_equal": reference["platform-observed.txt"] == other["platform-observed.txt"],
            "installed_metadata_equal": reference["installed.txt"] == other["installed.txt"],
            "seeds": comparisons,
            "aggregate_matches": {key: sum(r["matches"][key] for r in comparisons.values()) for key in FIELDS}}


def audit(inputs):
    require(set(inputs) == set(SOURCES), "Expected exact four historical evidence inputs")
    reference = f6.archive(inputs["f5"])
    audited = {"f5": f6.audit_archive(reference)["totals"]}
    comparisons = {}
    for name, spec in SOURCES.items():
        if name == "f5":
            continue
        data = pinned_zip(inputs[name], spec, F6_NAMES)
        audited[name] = f6.audit_archive(data)["totals"]
        comparisons[name] = compare_archive(reference, data, spec)
    return {"schema": "sagallm-historical-f6-drift-history-v1", "scope": "SYNTHETIC_ONLY",
            "reference": SOURCES["f5"], "audited_totals": audited, "comparisons": comparisons,
            "historical_strict_failure": "PRESERVED", "root_cause": "NOT_ESTABLISHED",
            "gradient_trace_available": False, "cross_platform_reproducibility": "NOT_ESTABLISHED",
            "independent_benchmark": "NOT_RUN", "training_admission": "NOT_AUTHORIZED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCES:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit({k: getattr(args, k) for k in SOURCES})
    with args.output.open("xb") as f:
        f.write(f6.serialized(result))
    print("Historical mismatches preserved; no root-cause or training claim")


if __name__ == "__main__":
    main()
