"""M2.7-f4: read-only parent inspection, proposed eval plan and review preparation.

No production training, forward pass, evaluation encoding/scoring or Java execution.
The explicit executable mode denies before accessing any input.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile
import zipfile

import torch

from sagallm import java_curriculum_rights as rights
from sagallm import java_diverse_corpus as corpus
from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import model_snapshot, environment
from sagallm.curriculum_production_adapter import production_status
from sagallm.tokenization import load_tokenizer
from scripts import audit_curriculum_admission as admission
from scripts import audit_curriculum_wheel_lock as wheels
from scripts import audit_curriculum_pilot_inputs as inputs
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_v018_training as historical

require = rights.require
F3 = (15977113777, 47625388505, 2386,
      "4749cf9e0d732ce039d2bc7bbdd1753d874dd32d4cd67c6e202a5b74bfd9def9",
      "curriculum-admission-audit.json",
      "91fd96d8172b1f977ca501815cbcb3acf80f63ba2ca76759073b5019c3c75efe")
BEST_MEMBER = "java-context-model/java-sft-best.pt"
MAX_CHECKPOINT = 32*1024*1024


def inspect_checkpoint(raw, *, expected_sha256, expected_parameters, context, tokenizer_vocab,
                       tokenizer_sha256):
    """Only exact, bounded trusted bytes; weights-only CPU deserialization.

    No optimizer or RNG restore, model forward or training. The caller
    must obtain the expected digest independently of the input bytes.
    """
    require(type(raw) is bytes and 0<len(raw)<=MAX_CHECKPOINT and
            rights.sha(raw)==expected_sha256,"Checkpoint byte pin drift")
    require(type(expected_parameters) is int and 0<expected_parameters<=3_000_000
            and type(context) is int and 0<context<=384
            and type(tokenizer_vocab) is int and 4<=tokenizer_vocab<=262144,
            "Checkpoint inspection bounds")
    # The fixed historical checkpoint is a torch ZIP. Bound uncompressed
    # member sizes before the restricted loader. Never allowlist globals.
    with zipfile.ZipFile(BytesIO(raw)) as z:
        items=z.infolist()
        require(len(items)==len({i.filename for i in items})<=512
                and sum(i.file_size for i in items)<=MAX_CHECKPOINT
                and all(not i.flag_bits&1 and i.file_size<=MAX_CHECKPOINT for i in items),
                "Checkpoint archive bounds")
    state=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    require(type(state) is dict and type(state.get("config")) is dict
            and type(state.get("train_state")) is dict and
            type(state.get("step")) is int and 0<=state["step"]<=1500,
            "Checkpoint structure drift")
    require(state["train_state"].get("tokenizer_sha256")==tokenizer_sha256,
            "Checkpoint tokenizer drift")
    config=ModelConfig(**state["config"])
    require(config.to_dict()==state["config"] and config.parameter_count()==expected_parameters
            and config.max_position_embeddings==context
            and tokenizer_vocab<=config.vocab_size<=262144,
            "Checkpoint configuration drift")
    require(type(state["model"]) is dict or isinstance(state["model"],dict),
            "Checkpoint model state drift")
    with torch.random.fork_rng(devices=[]):
        model=SagaTransformer(config)
        expected=model.state_dict()
        actual=state["model"]
        require(set(expected)==set(actual),"Checkpoint tensor key drift")
        for name,tensor in actual.items():
            require(type(tensor) is torch.Tensor and tensor.device.type=="cpu"
                    and tensor.dtype==torch.float32 and tensor.shape==expected[name].shape
                    and bool(torch.isfinite(tensor).all()),"Checkpoint tensor layout/value drift")
        if config.tie_word_embeddings:
            require(torch.equal(actual["embedding.weight"].view(torch.int32),
                                actual["lm_head.weight"].view(torch.int32)),
                    "Checkpoint tied weight drift")
        model.load_state_dict(actual,strict=True)
        require(all(torch.equal(t.detach().view(torch.int32),actual[k].view(torch.int32))
                    for k,t in model.state_dict().items()),"Restored tensor drift")
        snap=model_snapshot(model)
    return {"checkpoint_sha256":expected_sha256,"checkpoint_step":state["step"],
            **snap,"tokenizer_vocab_size":tokenizer_vocab,
            "checkpoint_deserialized_weights_only":True,
            "optimizer_restored":False,"rng_restored":False,
            "forward_performed":False,"training_performed":False,
            "approval":"NOT_ESTABLISHED"}


def parent_and_evaluation(parent, inv):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        tok, manifest_bytes=inputs.parent_inputs(parent,root)
        manifest=json.loads(manifest_bytes)
        # Re-read the bounded member and compare its independent fixed digest
        # before any deserialization. No external or substituted checkpoint.
        with zipfile.ZipFile(parent) as z:
            info=z.getinfo(BEST_MEMBER)
            require(0<info.file_size<=MAX_CHECKPOINT and not info.flag_bits&1,
                    "Parent checkpoint bounds")
            raw=z.read(info)
            report_raw=z.read("java-context-model/train-report.json")
            require(len(report_raw)<=1024*1024 and rights.sha(report_raw)==historical.REPORT,
                    "Parent report pin drift")
            report=json.loads(report_raw)
        tokenizer=load_tokenizer(tok)
        parent_meta=inspect_checkpoint(raw,expected_sha256=historical.BEST,
            expected_parameters=1722048,context=384,tokenizer_vocab=tokenizer.vocab_size,
            tokenizer_sha256=historical.TOKENIZER)
        require(parent_meta["checkpoint_step"]==report["best_checkpoint_step"],
                "Parent best-step drift")
        data=root/"canonical"
        corpus.build_java_diverse_corpus(data)
        corpus.verify_java_diverse_corpus(data)
        require((data/"manifest.json").read_bytes()==manifest_bytes,
                "Evaluation manifest drift")
        selected={r["candidate_row_sha256"] for r in inv["rows"]}
        splits={}
        all_hashes=set()
        all_families=set()
        for name in ("train","validation","test"):
            raw=(data/(name+".jsonl")).read_bytes()
            meta=manifest["files"][name]
            require(rights.sha(raw)==meta["sha256"],"Evaluation split digest drift")
            rows=[json.loads(line) for line in raw.splitlines()]
            hashes=[inputs.row_hash(r) for r in rows]
            families={r["family"] for r in rows}
            require(len(rows)==meta["count"]==len(set(hashes))
                    and not all_hashes.intersection(hashes) and not selected.intersection(hashes)
                    and not all_families.intersection(families),
                    "Static evaluation membership collision")
            all_hashes.update(hashes)
            all_families.update(families)
            splits[name]={"rows":len(rows),"families":len(families),
                         "file_sha256":meta["sha256"],"ordered_row_sha256":pilot.digest(hashes)}
        require(not all_families.intersection(r["family"] for r in inv["rows"]),
                "Candidate family collision")
        for name in ("validation","test"):
            old=report["original_split_counts"][name]
            require(old["total"]==old["accepted"]==splits[name]["rows"]==228
                    and old["excluded_too_long"]==0 and old["families_accepted"]==10,
                    "Archived evaluation coverage drift")
    eval_plan={"schema":"sagallm-curriculum-evaluation-proposal-v1",
        "manifest_sha256":historical.DATA,"tokenizer_sha256":historical.TOKENIZER,
        "splits":splits,"membership":"ALL_CANONICAL_ROWS_IN_FILE_ORDER",
        "context":384,"batch_size":4,"overlength_policy":"FAIL_CLOSED_NO_TRUNCATION_OR_SUBSTITUTION",
        "validation_updates":[0,16,32,48,64],
        "frozen_parent_baseline":"SAME_VALIDATION_AND_TEST_MEMBERSHIP_NO_UPDATES",
        "comparisons":["TREATMENT_MINUS_TOKEN_MATCHED_CONTROL",
                       "TREATMENT_MINUS_ORIGINAL_CONTROL","EACH_ARM_MINUS_FROZEN_PARENT"],
        "seed_aggregation":"REPORT_ALL_THREE_PAIRED_DELTAS_AND_ARITHMETIC_MEAN_NO_SIGNIFICANCE_CLAIM",
        "primary_metric":"SUM_RESPONSE_CROSS_ENTROPY_DIVIDED_BY_SUPERVISED_TOKENS",
        "selection":"LOWEST_FINITE_VALIDATION_LOSS_EARLIEST_UPDATE_ON_EXACT_TIE",
        "incomplete_run_policy":"NO_COMPARATIVE_CLAIM",
        "test_policy":"SCORE_ONLY_AFTER_ALL_VALIDATION_SELECTIONS_AND_CHECKPOINT_HASHES_FROZEN",
        "test_model_selection":False,"all_arms_identical_membership":True,
        "static_family_disjoint":True,"semantic_independence":"NOT_ESTABLISHED",
        "independent_benchmark":"NOT_ESTABLISHED","evaluation_encoding":"NOT_RUN",
        "evaluation_scoring":"NOT_RUN","protocol_approval":"NOT_ESTABLISHED",
        "historical_fit_evidence":"228_ROWS_PER_SPLIT_ACCEPTED_IN_V018_NOT_FRESH_ENCODING"}
    return parent_meta,{**eval_plan,"proposal_sha256":pilot.digest(eval_plan)}


def review_materials(inv):
    packet=rights.review_template(inv)
    candidates=inputs.reconstruct_candidates(inv)
    rows=[]
    for r in inv["rows"]:
        raw=candidates[r["candidate_row_sha256"]]
        rows.append({"row_id":r["id"],"candidate_row_sha256":r["candidate_row_sha256"],
                     "task_component":r["task_component"],"source_component":r["source_component"],
                     "family":r["family"],"language":r["language"],
                     "mixed_language_review_required":r["mixed_language_review_required"],
                     "exact_candidate":raw,"decision":"PENDING",
                     "checklist":["Meaning and Java 17 contract","Input/output and boundary cases",
                                  "Japanese/English readability","Reference implementation correctness",
                                  "Hidden overlap and independent judgment"]})
    return {"scope":"PRIVATE_REVIEW_MATERIAL_NOT_APPROVAL",
            "membership_sha256":inv["membership_sha256"],
            "packet":packet,"semantic_worksheets":rows,"rights_components":inv["components"],
            "canonical_parent_rights":"SEPARATE_REVIEW_REQUIRED",
            "training_admission":"NOT_AUTHORIZED"}


def build(args):
    previous=admission.pinned_report(args.admission,F3)
    require(previous["schema"]=="sagallm-curriculum-admission-audit-v1"
            and previous["membership_sha256"]==rights.MEMBERSHIP
            and previous["training_admission"]=="NOT_AUTHORIZED"
            and previous["blocking_count"]==12 and previous["training_performed"] is False,
            "Admission evidence scope drift")
    inv=rights.inventory(rights.read_report(args.refinement))
    entries=wheels.inventory(args.wheelhouse)
    manifest=json.loads(args.wheel_manifest.read_bytes())
    require(manifest["wheels"]==entries and args.wheel_lock.read_text()==wheels.lock_text(entries),
            "Final preflight wheel lock drift")
    installed=wheels.verify_installed(entries)
    parent, evaluation=parent_and_evaluation(args.parent,inv)
    review=review_materials(inv)
    if args.private_review_output is not None:
        # Never upload this file in public CI.
        import os
        fd=os.open(args.private_review_output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as f:f.write(pilot.serialized(review))
    return {"schema":"sagallm-curriculum-final-preflight-v1",
            "source_admission":{"artifact_id":F3[0],"run_id":F3[1],"report_sha256":F3[5]},
            "environment":{"wheel_manifest_sha256":wheels.sha(args.wheel_manifest),
                           "wheel_lock_sha256":wheels.sha(args.wheel_lock),
                           "installed":installed,"observed":environment(),
                           "full_platform_lock":"NOT_ESTABLISHED"},
            "parent":parent,"evaluation_proposal":evaluation,
            "review":{"rights_pending":len(review["packet"]["rights"]),
                      "semantics_pending":len(review["packet"]["semantics"]),
                      "packet_sha256":pilot.digest(review["packet"]),
                      "private_materials_generated_in_memory":True,
                      "human_approval":"NOT_ESTABLISHED"},
            "production_adapter":production_status(),"training_admission":"NOT_AUTHORIZED",
            "training_performed":False,"independent_evaluation":"NOT_RUN",
            "issue_22":"OPEN_NOT_RESOLVED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("admission","refinement","parent","output","wheelhouse","wheel-manifest","wheel-lock"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--private-review-output",type=Path)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit(admission.DENIAL)
    report=build(a)
    with a.output.open("xb") as f:f.write(pilot.serialized(report))
    print("Final preflight: NOT_AUTHORIZED")


if __name__=="__main__":
    main()
