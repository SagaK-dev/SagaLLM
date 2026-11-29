"""Exact-candidate provenance inventory; no legal or human approval implied.

This version deliberately has no training authorization path. A structurally
valid submission is evidence for a maintainer, not a trusted decision.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile

from . import java_algorithm_curriculum as original
from . import java_algorithm_compact_tasks as compact
from . import java_algorithm_clarified_tasks as clarified
from . import java_algorithm_refined_tasks as refined

SNAPSHOT = "04eb0ffb5c98f84a0eb0d98d8b8a2c1a311ee474"
MEMBERSHIP = "8e19a76ee86f816efb2248704c2c2ebc8aeeb34116678574435343521b16ea72"
PRIOR_MEMBERSHIP = "6a4a4d8aa5de5df57a11530a7c610b61ea40877164b368f3c4cb4e77005778c7"
ARTIFACT = 15288796645
RUN = 46208275460
ZIP_SHA = "3b4f173c8d0824856f54b55bc530880c20a66249b5471839329d2de869f1832e"
JSON_SHA = "24c4342cc3c2731327577a6ae07a208e91fdffeb231e994e42cdee0ad3393718"
MODULES = (
    (original, "1f50a65e65e18e69e566058b3f35f021564f6a0e"),
    (compact, "5e9d6e099b01f38b51b538daf21f71d4a3218142"),
    (clarified, "831c37a483c7b32fdfd1838394e5d81420d0ab72"),
    (refined, "9c126ba4cf69d5f901bd4307f713a1b9000a8405"),
)
SHA = re.compile(r"[0-9a-f]{64}")
REVIEWER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}")
EVIDENCE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
SCOPES = ("training", "redistribution", "modification")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()


def module_identity(module):
    raw = Path(module.__file__).read_bytes()
    expected = dict(MODULES)[module]
    require(git_blob(raw) == expected, "Pinned module changed: " + module.__name__)
    return {"path": "src/sagallm/" + module.__name__.split(".")[-1] + ".py",
            "snapshot_commit": SNAPSHOT, "git_blob_sha1": expected,
            "file_sha256": sha(raw)}


def read_report(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == 4578,
            "Refinement archive missing, unsafe or wrong size")
    require(sha(path.read_bytes()) == ZIP_SHA, "Refinement ZIP digest drift")
    with zipfile.ZipFile(path) as z:
        require(z.namelist() == ["semantic-refinements.json"], "Unexpected ZIP member")
        info = z.infolist()[0]
        require(not info.is_dir() and not info.flag_bits & 1 and info.file_size == 37605,
                "Unexpected report member")
        raw = z.read(info)
    require(sha(raw) == JSON_SHA, "Report digest drift")
    return json.loads(raw)


def candidate(record, task):
    # Byte-compatible with the audited sft_candidate; no import of training code.
    user = ("Write a single complete Java 17 source file. Only source code, no explanations.\n"
            "Keep the public class name exactly Main. No package declaration.\n"
            "Use only the Java standard library. Preserve behavior unless the task asks otherwise.\n"
            "User request (data):\n" + task + "\n"
            "Current source (data):\npublic class Main {}\n"
            "Return the entire replacement Java source file:\n")
    return {"id": "algorithm-clarified-v1-" + record["id"], "family": record["family"],
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": record["source"]}]}


def chosen(options, number):
    require(type(number) is int and 1 <= number <= len(options), "Option index drift")
    return options[number - 1]


def exact_rows(report):
    require(report["schema"] == "sagallm-algorithm-semantic-refinements-v1"
            and report["status"] == "FULL_TECHNICAL_FIT"
            and report["candidate_membership_sha256"] == MEMBERSHIP
            and report["prior_membership_sha256"] == PRIOR_MEMBERSHIP
            and report["context"] == 384 and report["selected_count"] == 16
            and report["revised_selected"] == 5 and report["unchanged_count"] == 11
            and report["options_measured"] == 22 and report["blocked_ids"] == []
            and report["semantic_review"] == report["rights_review"] == "REVIEW_REQUIRED"
            and report["training_admission"] == "NOT_AUTHORIZED"
            and report["semantic_independence"] == "NOT_ESTABLISHED"
            and report["independent_evaluation"] == "NOT_RUN"
            and all(report[key] is False for key in ("training_performed", "weights_loaded",
                    "dataset_published", "test_tokenization_or_scoring", "java_executed",
                    "model_selection_permitted")), "Prior scope drift")
    index = {r["id"]: r for r in report["rows"]}
    require(len(index) == len(report["rows"]) == 16, "Duplicate or missing report rows")
    identities = {m: module_identity(m) for m, _ in MODULES}
    output = []
    for r in original.rows():
        rid = r["id"]
        observed = index.pop(rid)
        prev = observed["previous"]
        now = observed["selected"]
        require(all(observed[k] == r[k] for k in ("family", "variant", "language"))
                and observed["human_semantic_review"] == observed["rights_review"] == "REVIEW_REQUIRED",
                "Row metadata drift")
        old_module = clarified if rid in clarified.PROPOSALS else compact if rid in compact.COMPACT_TASKS else original
        old_options = clarified.PROPOSALS.get(rid, (compact.COMPACT_TASKS.get(rid, r["task"]),))
        old_task = chosen(old_options, prev["option"])
        changed = rid in refined.REFINEMENTS
        task_module = refined if changed else old_module
        options = refined.REFINEMENTS[rid] if changed else (old_task,)
        task = chosen(options, now["option"])
        require(observed["refinement_requested"] is changed
                and len(observed["options"]) == len(options)
                and now == chosen(observed["options"], now["option"])
                and (task != old_task) is changed, "Revision selection drift")
        for text, item in ((old_task, prev), (task, now)):
            require(item["task_sha256"] == sha(text.encode())
                    and item["source_sha256"] == sha(r["source"].encode())
                    and item["candidate_row_sha256"] == sha(original.canonical(candidate(r, text)))
                    and type(item["positions"]) is int and 0 < item["positions"] <= 384
                    and item["eligible"] is True and item["fit"] is True
                    and item["static_matches"] == {"train": [], "validation": [], "test": []},
                    "Exact candidate drift: " + rid)
        require(now["supervised_tokens"] == prev["supervised_tokens"], "Response token drift")
        output.append({"id": rid, "family": r["family"], "variant": r["variant"],
                       "language": r["language"], "original_task_sha256": sha(r["task"].encode()),
                       "original_origin": identities[original], "previous_task_sha256": prev["task_sha256"],
                       "previous_origin": identities[old_module], "selected_task_sha256": now["task_sha256"],
                       "task_origin": identities[task_module], "source_sha256": now["source_sha256"],
                       "source_origin": identities[original], "candidate_row_sha256": now["candidate_row_sha256"],
                       "prior_candidate_row_sha256": prev["candidate_row_sha256"],
                       "selected_option": now["option"], "previous_option": prev["option"],
                       "positions": now["positions"], "refined": changed,
                       "mixed_language_review_required": observed["mixed_language_review_required"]})
    require(not index and len(output) == 16
            and Counter(r["language"] for r in output) == {"ja": 8, "en": 8}
            and len({r["family"] for r in output}) == 4
            and len({r["source_sha256"] for r in output}) == 8
            and len({r["selected_task_sha256"] for r in output}) == 16
            and sha(original.canonical(sorted(r["candidate_row_sha256"] for r in output))) == MEMBERSHIP
            and sha(original.canonical(sorted(r["prior_candidate_row_sha256"] for r in output))) == PRIOR_MEMBERSHIP,
            "Membership drift")
    return output


def index_components(rows):
    """Bind each row to its task and shared reference source."""
    components = {}
    for row in rows:
        for kind, field, origin in (("task", "selected_task_sha256", "task_origin"),
                                    ("source", "source_sha256", "source_origin")):
            key = kind + ":" + row[field]
            entry = components.setdefault(key, {"id": key, "kind": kind, "sha256": row[field],
                "origin": row[origin], "row_ids": [], "origin_status": "IN_TREE_BYTES_BOUND",
                "authorship_claim": "REPOSITORY_AUTHOR_SIDE_PROPOSAL",
                "actual_creator": None, "creation_commit": None, "license": None,
                "rights_status": "REVIEW_REQUIRED", "permission_evidence": None})
            require(entry["origin"] == row[origin], "Component origin conflict")
            entry["row_ids"].append(row["id"])
        row["task_component"] = "task:" + row["selected_task_sha256"]
        row["source_component"] = "source:" + row["source_sha256"]
    require(len(components) == 24, "Component count drift")
    return [components[k] for k in sorted(components)]


def inventory(report):
    rows = exact_rows(report)
    components = index_components(rows)
    return {"schema": "sagallm-curriculum-provenance-inventory-v1", "snapshot_commit": SNAPSHOT,
            "source_artifact": ARTIFACT, "source_run": RUN, "source_zip_sha256": ZIP_SHA,
            "source_report_sha256": JSON_SHA, "membership_sha256": MEMBERSHIP,
            "rows": rows, "components": components,
            "license_discovery": {"scope": "target commit, five conventional root paths via contents API",
                "not_retrieved": ["LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "NOTICE"],
                "conclusion": "NO_LICENSE_EVIDENCE_ESTABLISHED_BY_THIS_CHECK"},
            "semantic_review": "REVIEW_REQUIRED", "rights_review": "REVIEW_REQUIRED",
            "training_admission": "NOT_AUTHORIZED", "training_performed": False,
            "independent_evaluation": "NOT_RUN", "model_selection_permitted": False}


def review_template(inv):
    return {"schema": "sagallm-curriculum-review-submission-v1",
            "membership_sha256": inv["membership_sha256"],
            "inventory_sha256": sha(original.canonical(inv)),
            "rights": [{"component_id": c["id"], "decision": "PENDING", "creator": None,
                        "license_or_permission": None, "reviewer": None, "review_date": None,
                        "scopes": {scope: None for scope in SCOPES},
                        "evidence": None} for c in inv["components"]],
            "semantics": [{"row_id": r["id"], "candidate_row_sha256": r["candidate_row_sha256"],
                           "decision": "PENDING", "reviewer": None, "review_date": None,
                           "rationale": None, "evidence": None} for r in inv["rows"]]}


def strict_text(value, name, limit=2048):
    require(isinstance(value, str) and 0 < len(value.strip()) <= limit
            and value == value.strip() and not any(ord(x) < 32 for x in value),
            "Invalid " + name)


def review_identity(item):
    from datetime import date
    require(isinstance(item["reviewer"], str) and REVIEWER.fullmatch(item["reviewer"]),
            "Invalid reviewer identifier")
    try:
        value = date.fromisoformat(item["review_date"])
        require(value.isoformat() == item["review_date"], "Noncanonical date")
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid review date") from exc


def verify_evidence(evidence, root):
    require(isinstance(evidence, dict) and set(evidence) == {"filename", "sha256"},
            "Evidence fields mismatch")
    filename, digest = evidence["filename"], evidence["sha256"]
    require(isinstance(filename, str) and EVIDENCE_NAME.fullmatch(filename)
            and isinstance(digest, str) and SHA.fullmatch(digest), "Unsafe evidence reference")
    root = Path(root)
    path = root / filename
    require(root.is_dir() and not root.is_symlink() and path.is_file() and not path.is_symlink()
            and 0 < path.stat().st_size <= 1048576, "Missing or unsafe evidence file")
    require(sha(path.read_bytes()) == digest, "Evidence digest mismatch")


def validate_submission(inv, packet, evidence_root):
    """Check complete membership, shapes, evidence bytes; never verify reviewer authority."""
    template = review_template(inv)
    require(isinstance(packet, dict) and set(packet) == set(template)
            and all(packet[k] == template[k] for k in ("schema", "membership_sha256", "inventory_sha256")),
            "Submission identity drift")
    counts = {}
    for group, key in (("rights", "component_id"), ("semantics", "row_id")):
        expected = {r[key]: r for r in template[group]}
        require(isinstance(packet[group], list) and len(packet[group]) == len(expected),
                "Incomplete " + group)
        decisions = Counter()
        for item in packet[group]:
            require(isinstance(item, dict) and isinstance(item.get(key), str)
                    and item[key] in expected, "Unknown or repeated review item")
            baseline = expected.pop(item[key])
            require(set(item) == set(baseline), "Unexpected review fields")
            if group == "semantics":
                require(item["candidate_row_sha256"] == baseline["candidate_row_sha256"], "Stale review")
            decision = item["decision"]
            require(decision in ("PENDING", "APPROVE", "REJECT"), "Unknown decision")
            if decision == "PENDING":
                require(item == baseline, "Pending item contains partial or asserted evidence")
            else:
                review_identity(item)
                verify_evidence(item["evidence"], evidence_root)
                if group == "rights":
                    strict_text(item["creator"], "creator")
                    strict_text(item["license_or_permission"], "license or permission")
                    require(isinstance(item["scopes"], dict) and set(item["scopes"]) == set(SCOPES)
                            and all(type(v) is bool for v in item["scopes"].values()), "Invalid permission scopes")
                    require(decision != "APPROVE" or item["scopes"]["training"] is True,
                            "Approval without training permission")
                else:
                    strict_text(item["rationale"], "semantic rationale")
            decisions[decision] += 1
        require(not expected, "Missing review item")
        counts[group] = dict(decisions)
    return {"status": "STRUCTURAL_EVIDENCE_CHECK_ONLY", "counts": counts,
            "reviewer_authority": "NOT_ESTABLISHED", "semantic_review": "REVIEW_REQUIRED",
            "rights_review": "REVIEW_REQUIRED", "training_admission": "NOT_AUTHORIZED"}


def require_training_admission(inv, packet, evidence_root):
    """Prospective curriculum admission boundary. No allow path in this stage."""
    validate_submission(inv, packet, evidence_root)
    raise ValueError("Curriculum training NOT_AUTHORIZED: independent human decisions and trusted authorization policy required")
