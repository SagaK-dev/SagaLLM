"""Measure targeted semantic refinements against exact previous evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import zipfile

from sagallm.java_algorithm_curriculum import rows, canonical, sha
from sagallm.java_algorithm_compact_tasks import COMPACT_TASKS
from sagallm.java_algorithm_clarified_tasks import PROPOSALS
from sagallm.java_algorithm_refined_tasks import REFINEMENTS
from sagallm.java_diverse_corpus import build_java_diverse_corpus, verify_java_diverse_corpus
from sagallm.java_instruction_sft import sha_file
from sagallm.tokenization import load_tokenizer
from scripts.audit_algorithm_curriculum_admission import canonical_index, require
from scripts.audit_clarified_compact_prompts import check_option
from scripts.audit_algorithm_semantic_observations import read_archive, bind
from scripts.run_pinned_traced_context_pilot import PARENT_SIZE, PARENT_ZIP, DATA, CONTEXT

SEMANTIC_ZIP = "3899127d6b61ccff7376b5cd5146829d595db6527cf9821d3fc4df57cf9dee81"
SEMANTIC_JSON = "c07333267b6fb8ee1ca303e1627e9df7c54d7cb3326c1a1638dd7e33df0e8f39"
TOKENIZER = "186566808cb03e328cac9a6b7b384a8d0aefc54ccb83fbe97782a751726682fe"


def read_semantic(path, expected):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == 3921
            and sha_file(path) == SEMANTIC_ZIP, "Semantic ZIP drift")
    with zipfile.ZipFile(path) as z:
        require(z.namelist() == ["algorithm-semantic-observations.json"], "Semantic member drift")
        info = z.infolist()[0]
        require(not info.is_dir() and not info.flag_bits & 1 and 0 < info.file_size <= 65536,
                "Semantic member bounds")
        raw = z.read(info)
    require(sha(raw) == SEMANTIC_JSON and json.loads(raw) == expected, "Semantic replay drift")
    return expected


def extract_tokenizer(path, target):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == PARENT_SIZE
            and sha_file(path) == PARENT_ZIP, "Parent archive drift")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(0 < len(names) <= 64 and len(names) == len(set(names)), "Parent member drift")
        info = z.getinfo("java-sft-model/tokenizer.json")
        require(not info.is_dir() and not info.flag_bits & 1 and 0 < info.file_size <= 8*1024*1024,
                "Tokenizer member bounds")
        raw = z.read(info)
    require(sha(raw) == TOKENIZER, "Tokenizer digest drift")
    target.write_bytes(raw)


def pick(options):
    return next((o for o in options if o["eligible"]), None)


def measure(prior, semantic, tokenizer, index):
    flagged = {r["id"] for r in semantic["rows"] if r["ai_observation"] == "WORDING_REVIEW_FOCUS"}
    require(flagged == set(REFINEMENTS) and len(flagged) == 5, "Refinement scope drift")
    observations = {r["id"]: r for r in semantic["rows"]}
    old_rows = {r["id"]: r for r in prior["rows"]}
    result = []
    for record in rows():
        rid = record["id"]
        old = old_rows.pop("algorithm-clarified-v1-" + rid)
        selected = old["selected"]
        review = observations.pop(rid)
        previous_task = PROPOSALS.get(rid, (COMPACT_TASKS.get(rid, record["task"]),))[selected["option"]-1]
        measured = check_option(record, previous_task, tokenizer, index)
        require(measured == {k:v for k,v in selected.items() if k != "option"},
                "Prior selected measurement drift: " + rid)
        require(review["selected_task_sha256"] == measured["task_sha256"]
                and review["source_sha256"] == measured["source_sha256"], "Prior review binding drift")
        texts = REFINEMENTS.get(rid, (previous_task,))
        require(len(set(texts)) == len(texts) and all(texts), "Duplicate or empty option")
        if rid in flagged:
            require(previous_task not in texts, "Silent fallback to old prompt")
        options = []
        for n, task in enumerate(texts, 1):
            item = check_option(record, task, tokenizer, index)
            require(item["source_sha256"] == measured["source_sha256"]
                    and item["supervised_tokens"] == measured["supervised_tokens"],
                    "Response drift: " + rid)
            options.append({"option": n, **item})
        choice = pick(options)
        if rid not in flagged:
            require(choice is not None and {k:v for k,v in choice.items() if k != "option"} == measured,
                    "Unchanged row drift: " + rid)
        elif choice is not None:
            require(choice["task_sha256"] != measured["task_sha256"], "Refinement not changed")
        result.append({"id":rid, "family":record["family"], "variant":record["variant"],
                       "language":record["language"], "previous":selected,
                       "refinement_requested":rid in flagged, "options":options,
                       "selected":choice, "position_delta":None if choice is None else choice["positions"]-selected["positions"],
                       "human_semantic_review":"REVIEW_REQUIRED", "rights_review":"REVIEW_REQUIRED",
                       "mixed_language_review_required":rid == "unweighted_graph_distance-floyd-ja"})
    require(not observations and not old_rows and len(result) == 16, "Row coverage drift")
    selected = [r for r in result if r["selected"] is not None]
    require(len({r["selected"]["task_sha256"] for r in selected}) == len(selected), "Task collision")
    require(len({r["selected"]["candidate_row_sha256"] for r in selected}) == len(selected), "Row collision")
    full = len(selected) == 16
    return {"schema":"sagallm-algorithm-semantic-refinements-v1",
            "status":"FULL_TECHNICAL_FIT" if full else "BLOCKED_INCOMPLETE_FIT",
            "context":CONTEXT, "prior_semantic_artifact":15286688230,
            "prior_semantic_zip_sha256":SEMANTIC_ZIP,"prior_semantic_report_sha256":SEMANTIC_JSON,
            "prior_clarified_artifact":15264601685,
            "prior_membership_sha256":prior["candidate_membership_sha256"],
            "tokenizer_sha256":TOKENIZER,"canonical_manifest_sha256":DATA,
            "selected_count":len(selected),"selected_by_language":dict(Counter(r["language"] for r in selected)),
            "revised_selected":sum(r["refinement_requested"] for r in selected),
            "unchanged_count":11,"options_measured":sum(len(r["options"]) for r in result),
            "blocked_ids":[r["id"] for r in result if r["selected"] is None],
            "candidate_membership_sha256":sha(canonical(sorted(r["selected"]["candidate_row_sha256"] for r in selected))) if full else None,
            "max_selected_positions":max((r["selected"]["positions"] for r in selected),default=0),
            "rows":result, "semantic_review":"REVIEW_REQUIRED","rights_review":"REVIEW_REQUIRED",
            "semantic_independence":"NOT_ESTABLISHED","training_admission":"NOT_AUTHORIZED",
            "training_performed":False,"weights_loaded":False,"dataset_published":False,
            "test_tokenization_or_scoring":False,"java_executed":False,
            "independent_evaluation":"NOT_RUN","model_selection_permitted":False}


def run(parent, clarified, semantic):
    prior = read_archive(clarified)
    observations = read_semantic(semantic, bind(prior))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tok = root/"tokenizer.json"
        extract_tokenizer(parent, tok)
        dataset = root/"canonical"
        build_java_diverse_corpus(dataset)
        verify_java_diverse_corpus(dataset)
        require(sha_file(dataset/"manifest.json") == DATA, "Canonical manifest drift")
        return measure(prior, observations, load_tokenizer(tok), canonical_index(dataset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent-zip","clarified-zip","semantic-zip","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    a = parser.parse_args()
    require(not a.output.exists(),"Refuse overwrite")
    report = run(a.parent_zip,a.clarified_zip,a.semantic_zip)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True))
