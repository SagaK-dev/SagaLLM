"""Replay the 16 selected measurements and evaluate one replacement for review."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sagallm import java_curriculum_rights as rights
from sagallm.java_algorithm_curriculum import canonical, rows, sha
from sagallm.java_diverse_corpus import build_java_diverse_corpus, verify_java_diverse_corpus
from sagallm.java_instruction_sft import sha_file
from sagallm.tokenization import load_tokenizer
from scripts.audit_algorithm_curriculum_admission import canonical_index, require
from scripts.audit_algorithm_semantic_refinements import DATA, TOKENIZER, extract_tokenizer
from scripts.audit_clarified_compact_prompts import check_option

TARGET = "unweighted_graph_distance-floyd-ja"
# The explicit version serves as a readability reference for the bilingual reviewer.
EXPLICIT = ("n m (u v)×m a b。無向、頂点0..n-1、1≤n≤20、0≤m≤190。"
            "Floyd法でa→bの最短辺数を出力。到達不能は-1。")
PROPOSED = "Floyd: V=[0,n); n=1..20 m=0..190 無向(u v)*m a b -> 最短辺数(不通=-1)"


def replay(parent, refinement):
    previous = rights.read_report(refinement)
    bound = rights.exact_rows(previous)
    archive_rows = {row["id"]: row["selected"] for row in previous["rows"]}
    records = {row["id"]: row for row in rows()}

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        tokenizer_file = root / "tokenizer.json"
        extract_tokenizer(parent, tokenizer_file)
        tokenizer = load_tokenizer(tokenizer_file)
        dataset = root / "canonical"
        build_java_diverse_corpus(dataset)
        verify_java_diverse_corpus(dataset)
        require(sha_file(dataset / "manifest.json") == DATA, "Canonical manifest drift")
        index = canonical_index(dataset)

        measurements = {}
        for entry in bound:
            rid = entry["id"]
            record = records[rid]
            texts = (record["task"], rights.compact.COMPACT_TASKS.get(rid, record["task"]),
                     *rights.clarified.PROPOSALS.get(rid, ()), *rights.refined.REFINEMENTS.get(rid, ()))
            matches = {t for t in texts if sha(t.encode()) == entry["selected_task_sha256"]}
            require(len(matches) == 1, "Cannot resolve selected task: " + rid)
            baseline = check_option(record, matches.pop(), tokenizer, index)
            expected = {k: v for k, v in archive_rows[rid].items() if k != "option"}
            require(baseline == expected and baseline["eligible"], "Baseline replay drift: " + rid)
            measurements[rid] = baseline

        target = records[TARGET]
        old = measurements[TARGET]
        explicit = check_option(target, EXPLICIT, tokenizer, index)
        proposed = check_option(target, PROPOSED, tokenizer, index)
        require(proposed["eligible"] and proposed["task_sha256"] != old["task_sha256"],
                "Revision ineligible or unchanged")
        require(proposed["source_sha256"] == old["source_sha256"]
                and proposed["supervised_tokens"] == old["supervised_tokens"],
                "Reference response drift")

    measurements[TARGET] = proposed
    proposed_members = [row["candidate_row_sha256"] for row in measurements.values()]
    require(len(set(proposed_members)) == 16, "Duplicate candidate in proposed membership")
    return {
        "schema": "sagallm-floyd-ja-prompt-review-v1",
        "row_id": TARGET,
        "previous_artifact_id": rights.ARTIFACT,
        "previous_artifact_sha256": rights.ZIP_SHA,
        "tokenizer_sha256": TOKENIZER,
        "canonical_manifest_sha256": DATA,
        "baseline_rows_replayed": len(bound),
        "unchanged_rows": len(bound) - 1,
        "previous_membership_sha256": rights.MEMBERSHIP,
        "proposed_membership_sha256": sha(canonical(sorted(proposed_members))),
        "previous": old,
        "explicit_japanese_reference": explicit,
        "proposed": proposed,
        "status": "PROPOSED_FOR_BILINGUAL_REVIEW",
        "semantic_review": "REVIEW_REQUIRED",
        "rights_review": "REVIEW_REQUIRED",
        "training_admission": "NOT_AUTHORIZED",
        "independent_evaluation": "NOT_RUN",
        "training_performed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-zip", type=Path, required=True)
    parser.add_argument("--refinement-zip", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.parent_zip, args.refinement_zip), sort_keys=True, indent=2))
