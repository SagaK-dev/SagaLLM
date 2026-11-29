"""Exact TRAIN-only bounds for equal-response-token slot replacement.

A bound is not an authorization, a new schedule, or a training result.
"""
import argparse
import json
from pathlib import Path
import tempfile

from sagallm import java_curriculum_rights as rights
from sagallm import java_diverse_corpus as corpus
from sagallm.java_instruction_sft import interleaved_order
from sagallm.tokenization import load_tokenizer
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_pilot_inputs as inputs
from scripts import audit_curriculum_training_readiness as readiness

require = rights.require
ARTIFACT = 15296383252
RUN = 46227529064
ZIP = "e8a9e6320ca7117d4a75cd4b48d536890cd7e74c46c245f51225cf08f0554f26"
REPORT = "83470f22a6245bbd3f063a57d7b9c55d02998094d4f508e9bc1727f2bdf49b19"


def bounds(pool, shared, count, target):
    """Extrema over distinct pool rows outside the shared slot set."""
    require(type(count) is int and count>0 and type(target) is int and target>0,
            "Invalid target/count")
    require(len({r["row_sha256"] for r in pool})==len(pool), "Duplicate pool row")
    require(shared <= {r["row_sha256"] for r in pool}, "Unknown shared row")
    allowed=[r for r in pool if r["row_sha256"] not in shared]
    require(len(allowed)>=count and all(type(r["supervised"]) is int and
                r["supervised"]>0 for r in allowed), "Invalid replacement pool")
    ordered=sorted(allowed,key=lambda r:(r["supervised"],r["row_sha256"]))
    low,high=ordered[:count],ordered[-count:]
    lo=sum(r["supervised"] for r in low)
    hi=sum(r["supervised"] for r in high)
    status=("IMPOSSIBLE_OUTSIDE_EXACT_BOUNDS" if not lo<=target<=hi else
            "FEASIBLE_AT_EXTREMUM" if target in (lo,hi) else
            "NOT_ESTABLISHED_WITHIN_BOUNDS")
    return {"eligible_canonical_rows":len(allowed),"replacement_count":count,
            "target_candidate_supervised_tokens":target,
            "min_canonical_supervised_tokens":lo,"max_canonical_supervised_tokens":hi,
            "unavoidable_absolute_gap_lower_bound":max(lo-target,target-hi,0),
            "equal_response_token_status":status,
            "min_witness_sha256":pilot.digest(low),"max_witness_sha256":pilot.digest(high)}


def build(args):
    replay=inputs.build(args)
    archive=readiness.read_archive(args.bound,(ARTIFACT,2388,ZIP,{
        "curriculum-pilot-inputs.json":(len(pilot.serialized(replay)),REPORT)}))
    require(archive["curriculum-pilot-inputs.json"]==replay,"Input report replay drift")
    inv=rights.inventory(rights.read_report(args.refinement))
    candidates=inputs.reconstruct_candidates(inv)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        tok_path,manifest=inputs.parent_inputs(args.parent,root)
        tokenizer=load_tokenizer(tok_path)
        data=root/"canonical"
        corpus.build_java_diverse_corpus(data)
        corpus.verify_java_diverse_corpus(data)
        require((data/"manifest.json").read_bytes()==manifest,"Manifest drift")
        rows=[json.loads(line) for line in (data/"train.jsonl").read_text(encoding="utf8").splitlines()]
        pool=[inputs.measure(row,tokenizer) for row in rows]
        require(len(pool)==17080 and len({r["row_sha256"] for r in pool})==17080,
                "TRAIN pool coverage drift")
        candidate_measures={h:inputs.measure(row,tokenizer) for h,row in candidates.items()}
        target=sum(r["supervised"] for r in candidate_measures.values())
        results=[]
        for plan in replay["prospective_schedules"]:
            seed=plan["seed"]
            control=[pool[i] for i in interleaved_order(rows,seed)[:pilot.SLOTS]]
            require(pilot.digest(control)==plan["control_mapping_sha256"] and
                    inputs.totals(control)==plan["control"],"Control mapping drift")
            positions=set(plan["replacement_positions"])
            shared={r["row_sha256"] for i,r in enumerate(control) if i not in positions}
            require(len(shared)==240 and len(positions)==16,"Shared slot drift")
            original=sum(r["supervised"] for i,r in enumerate(control) if i in positions)
            require(target-original==plan["delta_treatment_minus_control"]["supervised_tokens"],
                    "Replacement delta drift")
            result=bounds(pool,shared,16,target)
            result.update({"seed":seed,"original_replacement_supervised_tokens":original,
                           "original_gap":target-original,"shared_slots":len(shared)})
            results.append(result)
    return {"schema":"sagallm-curriculum-token-budget-feasibility-v1",
            "status":"TRAIN_ONLY_EXACT_EXTREMA_MEASURED_BLOCKED",
            "input_artifact_id":ARTIFACT,"input_run_id":RUN,"input_zip_sha256":ZIP,
            "input_report_sha256":REPORT,"membership_sha256":rights.MEMBERSHIP,
            "canonical_train_rows_measured":len(pool),"candidate_rows_measured":len(candidate_measures),
            "canonical_response_tokens_max":max(r["supervised"] for r in pool),
            "candidate_response_tokens_total":target,
            "scope":"FIXED_240_SHARED_SLOTS_16_DISTINCT_CANONICAL_REPLACEMENTS_NO_ADDITIONAL_CONSTRAINTS",
            "results":results,"token_matching_schedule_selected":False,
            "padded_compute_matching":"NOT_ESTABLISHED",
            "semantic_independence":"NOT_ESTABLISHED",
            "training_admission":"NOT_AUTHORIZED","weights_loaded":False,
            "training_performed":False,"test_tokenization_or_scoring":False,
            "dataset_published":False,"java_executed":False,"independent_evaluation":"NOT_RUN",
            "model_selection_permitted":False,"issue_22":"OPEN_NOT_RESOLVED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","provenance","reference","boundary","repo","readiness","pilot","parent","bound"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--require-executable",action="store_true")
    args=p.parse_args()
    report=build(args)
    if args.output:
        with args.output.open("xb") as f:
            f.write(pilot.serialized(report))
    print(json.dumps(report,sort_keys=True))
    if args.require_executable:
        raise SystemExit("Token feasibility audit BLOCKED: training not authorized")


if __name__=="__main__":
    main()
