"""Artifact-backed positive and negative checks for the semantic review aid."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from scripts import audit_algorithm_semantic_observations as audit


def reject(action, name):
    try:
        action()
    except ValueError:
        print("PASS reject", name)
        return
    raise AssertionError("Unexpected acceptance: " + name)


def check(path):
    report = audit.read_archive(path)
    result = audit.bind(report)
    assert result["counts"] == {
        "NO_MATERIAL_MISMATCH_IDENTIFIED": 11, "WORDING_REVIEW_FOCUS": 5}
    assert all(r["human_semantic_review"] == r["rights_review"] == "REVIEW_REQUIRED"
               for r in result["rows"])
    assert result["training_admission"] == "NOT_AUTHORIZED"
    print("PASS pinned 16-row review")
    for key, value in [
        ("semantic_review", "APPROVED"), ("rights_review", "APPROVED"),
        ("training_admission", "AUTHORIZED"), ("training_performed", True),
        ("candidate_membership_sha256", "0" * 64),
    ]:
        bad = deepcopy(report)
        bad[key] = value
        reject(lambda: audit.bind(bad), key)
    bad = deepcopy(report)
    bad["rows"][0]["selected"]["task_sha256"] = "0" * 64
    reject(lambda: audit.bind(bad), "selected task drift")
    bad = deepcopy(report)
    bad["rows"][0]["selected"]["source_sha256"] = "0" * 64
    reject(lambda: audit.bind(bad), "source drift")
    bad = deepcopy(report)
    bad["rows"].append(deepcopy(bad["rows"][0]))
    reject(lambda: audit.bind(bad), "duplicate row")
    rid = "edit_distance-rolling-ja"
    with patch.dict(audit.PROPOSALS, {rid: ("changed", "other")}):
        reject(lambda: audit.bind(report), "proposal text changed")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "tampered.zip"
        raw = bytearray(path.read_bytes())
        raw[0] ^= 1
        p.write_bytes(raw)
        reject(lambda: audit.read_archive(p), "archive tampered")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
