"""Bind PR #121's measured prompt to a separate, pending review inventory."""
import ast
from copy import deepcopy
import json
from pathlib import Path

from sagallm import java_curriculum_rights as rights
from sagallm.java_algorithm_curriculum import canonical, rows, sha

ROOT = Path(__file__).resolve().parents[1]
PROPOSAL_COMMIT = "23e94f742b0ae66a2933b82dffa37cf53b00953e"
SOURCE = "scripts/audit_floyd_japanese_prompt.py"
SOURCE_SHA = "eaa5f8d9e7bee8e5c84d4b146aa723dd432d874e32fa88fc9d0a115472c8584d"
REPORT = "experiments/floyd_ja_prompt_review.json"
REPORT_SHA = "6b5eff37078229ce80aae9657aa13cf28eaeb834cf165fc125254ea9ad053896"


def proposal_inventory(baseline):
    report_bytes = (ROOT / REPORT).read_bytes()
    source = (ROOT / SOURCE).read_bytes()
    rights.require(sha(report_bytes) == REPORT_SHA and sha(source) == SOURCE_SHA,
                   "PR #121 evidence digest mismatch")
    report = json.loads(report_bytes)
    rights.require(baseline["membership_sha256"] == report["previous_membership_sha256"],
                   "Baseline membership mismatch")
    # Only read the literal in the pinned file. Private review needs no ML runtime.
    task, = [ast.literal_eval(node.value) for node in ast.parse(source).body
             if isinstance(node, ast.Assign) and any(isinstance(name, ast.Name)
                and name.id == "PROPOSED" for name in node.targets)]
    proposed_rows = deepcopy(baseline["rows"])
    target, = [r for r in proposed_rows if r["id"] == report["row_id"]]
    record = next(r for r in rows() if r["id"] == target["id"])
    previous, proposed = report["previous"], report["proposed"]
    rights.require(previous["candidate_row_sha256"] == target["candidate_row_sha256"]
                   and previous["task_sha256"] == target["selected_task_sha256"]
                   and proposed["source_sha256"] == target["source_sha256"] == sha(record["source"].encode())
                   and sha(task.encode()) == proposed["task_sha256"]
                   and sha(canonical(rights.candidate(record, task))) == proposed["candidate_row_sha256"],
                   "Proposal row identity mismatch")

    target.update(previous_task_sha256=target["selected_task_sha256"], previous_origin=target["task_origin"],
                  previous_option=target["selected_option"], prior_candidate_row_sha256=target["candidate_row_sha256"],
                  selected_task_sha256=proposed["task_sha256"], candidate_row_sha256=proposed["candidate_row_sha256"],
                  task_origin={"path": SOURCE, "snapshot_commit": PROPOSAL_COMMIT,
                               "git_blob_sha1": rights.git_blob(source), "file_sha256": SOURCE_SHA},
                  positions=proposed["positions"], selected_option=None, selection_key="proposed")
    membership = sha(canonical(sorted(r["candidate_row_sha256"] for r in proposed_rows)))
    rights.require(membership == report["proposed_membership_sha256"], "Proposal membership mismatch")
    return {
        "schema": "sagallm-floyd-proposed-review-inventory-v1",
        "status": "PROPOSED_FOR_BILINGUAL_REVIEW",
        "snapshot_commit": PROPOSAL_COMMIT,
        "measurement_report": REPORT,
        "measurement_report_sha256": REPORT_SHA,
        "baseline_inventory_sha256": sha(canonical(baseline)),
        "baseline_membership_sha256": baseline["membership_sha256"],
        "membership_sha256": membership,
        "rows": proposed_rows,
        "components": rights.index_components(proposed_rows),
        "rights_review": "REVIEW_REQUIRED",
        "semantic_review": "REVIEW_REQUIRED",
        "training_admission": "NOT_AUTHORIZED",
    }
