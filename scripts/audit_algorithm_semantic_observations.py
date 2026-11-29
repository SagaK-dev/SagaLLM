"""Bind AI-assisted curriculum observations to exact PR #115 evidence.

This is a fail-closed review aid, not approval or a training admission gate.
No model, tokenizer, generated Java or held-out data is loaded.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

from sagallm import java_algorithm_curriculum, java_algorithm_compact_tasks, java_algorithm_clarified_tasks
from sagallm.java_algorithm_curriculum import rows, canonical
from sagallm.java_algorithm_compact_tasks import COMPACT_TASKS
from sagallm.java_algorithm_clarified_tasks import PROPOSALS

HEAD = "16f66a4c23da549ccb03c399f9d886c13ed50bbe"
RUN = 46147746103
ARTIFACT = 15264601685
ZIP_SHA = "bded1ddbee9896d6d80fbe7c8cb4575ccd04e881d9111ef92704b109ab359e3e"
REPORT_SHA = "d2ec7ea34b7f245d7bca7ba8782cd33ba6d0f7dd8dabb8bcb37b43448b38c253"
MEMBERSHIP = "6a4a4d8aa5de5df57a11530a7c610b61ea40877164b368f3c4cb4e77005778c7"
# These are AI-assisted textual observations, not independent or human review.
# First value is the exact reviewed option. Second value flags residual wording.
NOTES = {
    "edit_distance-matrix-ja": (1, False, "[a-z]{1,20} preserves the nonempty ASCII domain and unit costs; 2-D DP matches the source."),
    "edit_distance-matrix-en": (1, False, "Original wording unchanged; matrix DP, domain and costs explicit."),
    "edit_distance-rolling-ja": (1, True, "1-D DP row update is compatible with the source but does not expressly require alternating rows; confirm or tighten the variant constraint."),
    "edit_distance-rolling-en": (1, False, "Original wording unchanged; rolling one-dimensional rows explicit."),
    "interval_union_length-coverage-ja": (1, False, "Integer endpoints, half-open intervals, bounds, union length and boolean unit coverage preserved; boundedness follows from endpoint limits."),
    "interval_union_length-coverage-en": (1, False, "Original wording unchanged; bounded boolean unit coverage explicit."),
    "interval_union_length-sort_merge-ja": (3, False, "Integer pairs and half-open notation preserve the domain; sort/merge and total union length explicit. Count-first notation is compact."),
    "interval_union_length-sort_merge-en": (1, False, "Original wording unchanged; sorting and merging overlapping intervals matches the source."),
    "range_sum_queries-direct-ja": (1, False, "Inclusive endpoints explicit; bounds give zero-based indices; one sum per line and direct summation preserved."),
    "range_sum_queries-direct-en": (1, False, "Original wording unchanged; direct sum for each query explicit."),
    "range_sum_queries-prefix-ja": (1, False, "Inclusive endpoints explicit; bounds give zero-based indices; one sum per line and prefix sums preserved."),
    "range_sum_queries-prefix-en": (1, False, "Original wording unchanged; prefix sums explicit."),
    "unweighted_graph_distance-bfs-ja": (1, True, "Input order and queue BFS preserved; a-b and the shorthand for impossible require interpreting a to b and unreachable, not subtraction or invalid input."),
    "unweighted_graph_distance-bfs-en": (1, True, "Minimum hops and queue BFS retained; 'or -1' omits an explicit unreachable condition. Confirm the convention."),
    "unweighted_graph_distance-floyd-ja": (4, True, "Full Floyd-Warshall name and no path=-1 retained; mixed-language min hops(a,b) and integer vertex notation require bilingual confirmation."),
    "unweighted_graph_distance-floyd-en": (1, True, "Minimum hops and full algorithm name retained; 'or -1' omits an explicit unreachable condition. Confirm the convention."),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_archive(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == 5115,
            "Archive size or type mismatch")
    raw = path.read_bytes()
    require(digest(raw) == ZIP_SHA, "Archive digest mismatch")
    with zipfile.ZipFile(path) as archive:
        require(archive.namelist() == ["clarified-compact-prompts.json"], "Member mismatch")
        info = archive.infolist()[0]
        require(not info.is_dir() and not info.flag_bits & 1 and 0 < info.file_size <= 131072,
                "Member bounds")
        raw = archive.read(info)
    require(digest(raw) == REPORT_SHA, "Report digest mismatch")
    return json.loads(raw)


def bind(report):
    # The original wording must not drift even when a replacement is selected.
    for module, expected in (
        (java_algorithm_curriculum, "1f50a65e65e18e69e566058b3f35f021564f6a0e"),
        (java_algorithm_compact_tasks, "5e9d6e099b01f38b51b538daf21f71d4a3218142"),
        (java_algorithm_clarified_tasks, "831c37a483c7b32fdfd1838394e5d81420d0ab72"),
    ):
        raw = Path(module.__file__).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()
        require(blob == expected, "Reviewed module drift: " + module.__name__)
    require(report["schema"] == "sagallm-clarified-compact-prompts-v1"
            and report["status"] == "FULL_TECHNICAL_FIT"
            and report["context"] == 384 and report["selected_count"] == 16
            and report["options_measured"] == 26 and report["blocked_ids"] == []
            and report["candidate_membership_sha256"] == MEMBERSHIP
            and report["semantic_review"] == "REVIEW_REQUIRED"
            and report["rights_review"] == "REVIEW_REQUIRED"
            and report["training_admission"] == "NOT_AUTHORIZED"
            and report["training_performed"] is False
            and report["weights_loaded"] is False
            and report["dataset_published"] is False
            and report["test_tokenization_or_scoring"] is False
            and report["independent_evaluation"] == "NOT_RUN"
            and report["model_selection_permitted"] is False,
            "Prior report scope mismatch")
    prefix = "algorithm-clarified-v1-"
    index = {item["id"]: item for item in report["rows"]}
    originals = {r["id"]: r for r in rows()}
    require(len(index) == len(report["rows"]) == len(originals) == len(NOTES) == 16
            and set(originals) == set(NOTES), "Review membership mismatch")
    result = []
    for rid, r in sorted(originals.items()):
        item = index.pop(prefix + rid)
        selected = item["selected"]
        option, focus, note = NOTES[rid]
        task_options = PROPOSALS.get(rid, (COMPACT_TASKS.get(rid, r["task"]),))
        task = task_options[option - 1]
        require(len(item["options"]) == len(task_options)
                and selected == item["options"][option - 1]
                and selected["option"] == option
                and selected["eligible"] is True and selected["fit"] is True
                and 0 < selected["positions"] <= 384
                and not any(selected["static_matches"].values())
                and selected["task_sha256"] == digest(task.encode())
                and selected["source_sha256"] == digest(r["source"].encode())
                and all(item[k] == r[k] for k in ("family", "variant", "language")),
                "Reviewed row drift: " + rid)
        result.append({"id": rid, "family": r["family"], "variant": r["variant"],
                       "language": r["language"], "selected_option": option,
                       "positions": selected["positions"],
                       "original_task_sha256": digest(r["task"].encode()),
                       "selected_task_sha256": selected["task_sha256"],
                       "source_sha256": selected["source_sha256"],
                       "candidate_row_sha256": selected["candidate_row_sha256"],
                       "ai_observation": "WORDING_REVIEW_FOCUS" if focus else "NO_MATERIAL_MISMATCH_IDENTIFIED",
                       "note": note, "human_semantic_review": "REVIEW_REQUIRED",
                       "rights_review": "REVIEW_REQUIRED"})
    require(not index and Counter(r["language"] for r in result) == {"ja": 8, "en": 8}
            and len({r["source_sha256"] for r in result}) == 8
            and digest(canonical(sorted(r["candidate_row_sha256"] for r in result))) == MEMBERSHIP,
            "Review coverage drift")
    return {"schema": "sagallm-algorithm-semantic-observations-v1",
            "status": "AI_ASSISTED_REVIEW_RECORDED", "reviewed_head": HEAD,
            "prior_run": RUN, "prior_artifact": ARTIFACT, "prior_zip_sha256": ZIP_SHA,
            "prior_report_sha256": REPORT_SHA, "candidate_membership_sha256": MEMBERSHIP,
            "counts": dict(Counter(r["ai_observation"] for r in result)),
            "rows": result, "semantic_review": "REVIEW_REQUIRED",
            "rights_review": "REVIEW_REQUIRED", "semantic_independence": "NOT_ESTABLISHED",
            "training_admission": "NOT_AUTHORIZED", "training_performed": False,
            "independent_evaluation": "NOT_RUN", "model_selection_permitted": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-zip", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = bind(read_archive(a.audit_zip))
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, sort_keys=True, indent=2)
        out.write("\n")
    print(json.dumps(report["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
