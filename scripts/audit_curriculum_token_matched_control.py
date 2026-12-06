"""Find a response-token-matched alternative control, without training.

Keep 240 shared rows and 64 update groups. Relax the number of canonical
rows in the control only. All matching is based on full response labels,
not truncated examples or held-out evaluation.
"""
import argparse
from collections import defaultdict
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
from scripts import audit_curriculum_token_budget as budget

require = rights.require
ARTIFACT = 15296438318
RUN = 46227783025
ZIP = "c54c62da65b78769813c68c26935eb8b361e1cb594cfe148f6da3a8568ad59c2"
REPORT = "4a2409a2f9582c5eea22ba9c2aba7a363da222438eed0d0a1555855d3c9c0cec"


def exact_subset(pool, target, excluded):
    """Deterministic minimum-cardinality subset of distinct available rows.

    Retain at most target//length representatives of each length: no
    positive-length exact solution could use more of that length.
    Descending-sum DP prevents reuse of the same representative.
    """
    require(type(target) is int and 0 < target <= 384, "Invalid target")
    groups = defaultdict(list)
    for row in pool:
        n = row["supervised"]
        require(type(n) is int and n > 0, "Invalid response length")
        if row["row_sha256"] not in excluded and n <= target:
            groups[n].append(row)
    options = []
    for n, rows in sorted(groups.items()):
        options.extend(sorted(rows, key=lambda r:r["row_sha256"])[:target//n])
    dp = [None]*(target+1)
    dp[0] = ()
    for i, row in enumerate(options):
        n = row["supervised"]
        for total in range(target,n-1,-1):
            prev = dp[total-n]
            if prev is not None and (dp[total] is None or len(prev)+1 < len(dp[total])):
                dp[total] = prev+(i,)
    if dp[target] is None:
        return None
    chosen = [options[i] for i in dp[target]]
    require(sum(r["supervised"] for r in chosen)==target and
            len({r["row_sha256"] for r in chosen})==len(chosen),
            "Subset witness drift")
    return chosen


def group_metrics(groups):
    flat = [r for group in groups for r in group]
    require(len(groups)==pilot.STEPS and all(groups), "Update-group coverage")
    return {"updates":len(groups),"rows":len(flat),
            "unique_rows":len({r["row_sha256"] for r in flat}),
            "supervised_tokens":sum(r["supervised"] for r in flat),
            "sequence_positions":sum(r["positions"] for r in flat),
            "microbatches":sum((len(g)+pilot.BATCH-1)//pilot.BATCH for g in groups),
            "padded_positions":sum(len(chunk)*max(r["positions"] for r in chunk)
                for g in groups for chunk in
                (g[i:i+pilot.BATCH] for i in range(0,len(g),pilot.BATCH))),
            "family_count":len({r["family"] for r in flat})}


def alternative(pool, control, candidates, abstract, observed, *, collect=None):
    require(len({r["row_sha256"] for r in pool})==len(pool), "Duplicate pool identity")
    require(pilot.digest(control)==observed["control_mapping_sha256"],
            "Prior control mapping drift")
    ordered = sorted(candidates,key=lambda h:(
        rights.sha(("sagallm-pilot-v1:"+str(abstract["seed"])+":"+h).encode()),h))
    require(pilot.digest(ordered)==abstract["candidate_order_sha256"], "Candidate order drift")
    replacements=dict(zip(abstract["replacement_positions"],ordered))
    require(len(replacements)==16,"Replacement coverage drift")
    treatment=[candidates[replacements[i]] if i in replacements else r
               for i,r in enumerate(control)]
    require(pilot.digest(treatment)==observed["treatment_mapping_sha256"],
            "Prior treatment mapping drift")
    shared={r["row_sha256"] for i,r in enumerate(control) if i not in replacements}
    require(len(shared)==240,"Shared rows drift")
    used=set(shared)
    matched=[]
    witnesses=[]
    for i,r in enumerate(control):
        if i not in replacements:
            matched.append([r])
            continue
        target=candidates[replacements[i]]["supervised"]
        chosen=exact_subset(pool,target,used)
        if chosen is None:
            return {"seed":abstract["seed"],"status":"SEQUENTIAL_WITNESS_SEARCH_BLOCKED",
                    "matched_replacements":len(witnesses),"failed_slot":i,
                    "global_infeasibility_proven":False}
        used.update(x["row_sha256"] for x in chosen)
        matched.append(chosen)
        witnesses.append({"slot":i,"candidate_sha256":replacements[i],
                          "target_supervised_tokens":target,
                          "canonical_rows":len(chosen),
                          "canonical_witness_sha256":pilot.digest(chosen)})
    control_groups=[control[i:i+pilot.BATCH] for i in range(0,len(control),pilot.BATCH)]
    treatment_groups=[treatment[i:i+pilot.BATCH] for i in range(0,len(treatment),pilot.BATCH)]
    matched_groups=[[r for chunk in matched[i:i+pilot.BATCH] for r in chunk]
                    for i in range(0,len(matched),pilot.BATCH)]
    tokens=lambda g:sum(r["supervised"] for r in g)
    require(all(tokens(a)==tokens(b) for a,b in zip(matched_groups,treatment_groups)),
            "Update-wise token mismatch")
    m=group_metrics(matched_groups)
    t=group_metrics(treatment_groups)
    c=group_metrics(control_groups)
    require(m["unique_rows"]==m["rows"] and t["unique_rows"]==t["rows"]
            and m["supervised_tokens"]==t["supervised_tokens"]
            and m["updates"]==t["updates"]==64,"Schedule accounting drift")
    if collect is not None:
        collect(abstract["seed"], observed["control_mapping_sha256"], {"canonical_only_control": control_groups,
            "canonical_with_replacement_treatment": treatment_groups,
            "token_matched_control": matched_groups})
    return {"seed":abstract["seed"],"status":"EXACT_UPDATE_WISE_TOKEN_WITNESS",
            "original_control":c,"treatment":t,"token_matched_control":m,
            "matched_control_mapping_sha256":pilot.digest(matched_groups),
            "treatment_update_groups_sha256":pilot.digest(treatment_groups),
            "per_update_token_counts_sha256":pilot.digest([tokens(g) for g in matched_groups]),
            "shared_canonical_rows":240,"matched_replacements":len(witnesses),
            "replacement_witnesses":witnesses,
            "delta_matched_control_minus_treatment":{k:m[k]-t[k] for k in m},
            "actual_optimizer_exposure":"NOT_RUN"}


def build(args, *, collect=None):
    previous=budget.build(args)
    pin=(ARTIFACT,1317,ZIP,{"curriculum-token-budget.json":
        (len(pilot.serialized(previous)),REPORT)})
    require(readiness.read_archive(args.feasibility,pin)["curriculum-token-budget.json"]==previous,
            "Feasibility replay drift")
    require(all(r["equal_response_token_status"]=="IMPOSSIBLE_OUTSIDE_EXACT_BOUNDS"
                for r in previous["results"]),"Unexpected prior feasibility scope")
    prior=readiness.build(args.refinement,args.provenance,args.reference,args.boundary,args.repo)
    inv=rights.inventory(rights.read_report(args.refinement))
    design=pilot.build_plan(prior,inv)
    bound=inputs.build(args)
    require(len(bound["prospective_schedules"])==len(design["design"]["plans"])==3,
            "Seed coverage drift")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        tok,manifest=inputs.parent_inputs(args.parent,root)
        tokenizer=load_tokenizer(tok)
        data=root/"canonical"
        corpus.build_java_diverse_corpus(data)
        corpus.verify_java_diverse_corpus(data)
        require((data/"manifest.json").read_bytes()==manifest,"Manifest drift")
        rows=[json.loads(line) for line in (data/"train.jsonl").read_text(encoding="utf8").splitlines()]
        pool=[inputs.measure(r,tokenizer) for r in rows]
        candidate_raw=inputs.reconstruct_candidates(inv)
        candidates={h:inputs.measure(r,tokenizer) for h,r in candidate_raw.items()}
        if collect is not None:
            raw_index={inputs.row_hash(r):r for r in rows}
            require(len(raw_index)==len(rows) and not set(raw_index)&set(candidate_raw),
                    "Raw row identity collision")
            raw_index.update(candidate_raw)
            def capture(seed, original_pin, arms):
                selected={r["row_sha256"]:raw_index[r["row_sha256"]]
                          for groups in arms.values() for g in groups for r in g}
                collect(seed, original_pin, arms, selected, tok.read_bytes())
        else:
            capture=None
        require(len(pool)==17080 and len(candidates)==16
                and sum(r["supervised"] for r in candidates.values())==previous["candidate_response_tokens_total"],
                "Pool or candidate coverage drift")
        results=[]
        for abstract,observed in zip(design["design"]["plans"],bound["prospective_schedules"]):
            require(abstract["seed"]==observed["seed"],"Seed binding drift")
            control=[pool[i] for i in interleaved_order(rows,abstract["seed"])[:pilot.SLOTS]]
            results.append(alternative(pool,control,candidates,abstract,observed,collect=capture))
    return {"schema":"sagallm-curriculum-token-matched-control-v1",
            "status":"PROSPECTIVE_ALTERNATIVE_ONLY_BLOCKED",
            "source_artifact_id":ARTIFACT,"source_run_id":RUN,"source_zip_sha256":ZIP,
            "source_report_sha256":REPORT,"membership_sha256":rights.MEMBERSHIP,
            "canonical_train_rows":len(pool),"candidate_rows":len(candidates),
            "results":results,"all_seeds_exact":all(r["status"]=="EXACT_UPDATE_WISE_TOKEN_WITNESS" for r in results),
            "design_change":"RELAX_CONTROL_ROW_COUNT_KEEP_SHARED_ROWS_AND_UPDATE_GROUPS",
            "future_loss_contract":"SUM_CROSS_ENTROPY_DIVIDE_BY_TOTAL_UPDATE_SUPERVISED_TOKENS",
            "future_accumulation_contract":"AT_MOST_FOUR_ROWS_PER_MICROBATCH_ONE_OPTIMIZER_STEP_PER_GROUP",
            "row_count_matched":False,"compute_matched":"NOT_ESTABLISHED",
            "adopted_for_training":False,"training_admission":"NOT_AUTHORIZED",
            "weights_loaded":False,"training_performed":False,"java_executed":False,
            "dataset_published":False,"test_tokenization_or_scoring":False,
            "independent_evaluation":"NOT_RUN","model_selection_permitted":False,
            "issue_22":"OPEN_NOT_RESOLVED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","provenance","reference","boundary","repo","readiness","pilot","parent","bound","feasibility"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    report=build(a)
    if a.output:
        with a.output.open("xb") as f:
            f.write(pilot.serialized(report))
    print(json.dumps(report,sort_keys=True))
    if a.require_executable:
        raise SystemExit("Token matched control BLOCKED: training not authorized")


if __name__=="__main__":
    main()
