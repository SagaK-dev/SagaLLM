"""Replay the pinned d3 schedule and bind d7/d8 plans without training."""
import argparse
from copy import deepcopy
from pathlib import Path

from sagallm import java_curriculum_rights as rights
from sagallm.curriculum_response_accumulation import prepare_v018_scheduled_group
from sagallm.curriculum_update_trace import prepared_entry, plan_pin
from sagallm.sft_lr_schedule import validate_schedule, step_lr
from scripts import audit_curriculum_token_matched_control as matched
from scripts import audit_curriculum_pilot_inputs as inputs
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_training_readiness as readiness
from scripts import audit_v018_training as historical

require = rights.require
RUN = 46228169048
ARTIFACT = 15296707336
ZIP = "20866b82641b4983a2b08e9db64049aa882cb478f623a7ee28e770db61fbfedf"
REPORT = "6fa595d4bcc9d18551f2fb5fb9e24426af315c1b75bd5fe19059d681312df1a5"
MEMBER = "curriculum-token-matched-control.json"
ARMS = ("canonical_only_control", "canonical_with_replacement_treatment", "token_matched_control")
# Proposed, not approved: historical v0.18 LR and weight decay, constant
# over the shorter pilot. No selection using held-out results.
LR = {"kind": "constant", "peak_lr": 0.00004, "warmup_steps": 0, "min_lr_ratio": 1}
OPTIMIZER = {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8,
             "weight_decay": 0.01, "gradient_clip_norm": 1.0,
             "amsgrad": False, "maximize": False, "foreach": False, "fused": False,
             "capturable": False, "differentiable": False,
             "fresh_optimizer_state": True}


def verify_d3(path, replay):
    pin = (ARTIFACT, 4020, ZIP, {MEMBER: (len(pilot.serialized(replay)), REPORT)})
    require(readiness.read_archive(path, pin)[MEMBER] == replay,
            "Pinned d3 replay drift")
    require(replay["all_seeds_exact"] is True and replay["training_admission"] == "NOT_AUTHORIZED"
            and replay["membership_sha256"] == rights.MEMBERSHIP
            and [r["seed"] for r in replay["results"]] == list(pilot.SEEDS),
            "Unexpected d3 replay scope")


def bind_arm(seed, arm, groups, raw_index, tokenizer_bytes, source, original_pin):
    require(type(seed) is int and seed in pilot.SEEDS and arm in ARMS,
            "Unknown experiment identity")
    require(source["seed"] == seed and len(groups) == pilot.STEPS, "Seed or update drift")
    schedule_pin = pilot.digest(groups)
    if arm == ARMS[0]:
        require(pilot.digest([r for g in groups for r in g]) == original_pin,
                "Original control schedule drift")
        expected = source["original_control"]
    elif arm == ARMS[1]:
        require(schedule_pin == source["treatment_update_groups_sha256"], "Treatment schedule drift")
        expected = source["treatment"]
    else:
        require(schedule_pin == source["matched_control_mapping_sha256"], "Matched control schedule drift")
        expected = source["token_matched_control"]
    require(matched.group_metrics(groups) == expected, "Arm metrics drift")
    tokens = [sum(r["supervised"] for r in group) for group in groups]
    if arm != ARMS[0]:
        require(pilot.digest(tokens) == source["per_update_token_counts_sha256"], "Paired token budget drift")
    plan = []
    runtime = None
    for i, group in enumerate(groups):
        hashes = [r["row_sha256"] for r in group]
        rows, meta = prepare_v018_scheduled_group([raw_index[h] for h in hashes],
            schedule=groups, expected_schedule_sha256=schedule_pin,
            update_index=i, tokenizer_bytes=tokenizer_bytes)
        entry, _ = prepared_entry(rows, hashes, pilot.BATCH)
        require(meta["encoded_group_sha256"] == entry["encoded_group_sha256"]
                and meta["row_sha256"] == hashes and meta["update_index"] == i
                and meta["supervised_tokens"] == entry["supervised_tokens"] == tokens[i]
                and meta["sequence_positions"] == entry["sequence_positions"]
                and meta["tokenizer_sha256"] == historical.TOKENIZER,
                "Prepared group evidence drift")
        observed = (meta["tokenizer_runtime_version"], meta["tokenizer_vocab_size"])
        require(runtime is None or runtime == observed, "Tokenizer runtime drift")
        runtime = observed
        plan.append(entry)
    require(sum(len(e["row_sha256"]) for e in plan) == expected["rows"]
            and sum(e["supervised_tokens"] for e in plan) == expected["supervised_tokens"]
            and sum(e["sequence_positions"] for e in plan) == expected["sequence_positions"]
            and sum(e["padded_positions"] for e in plan) == expected["padded_positions"]
            and sum((len(e["row_sha256"])+pilot.BATCH-1)//pilot.BATCH for e in plan) == expected["microbatches"],
            "Trace plan accounting drift")
    validate_schedule(LR, pilot.STEPS)
    contract = {"seed": seed, "arm": arm, "schedule_sha256": schedule_pin,
        "trace_plan_sha256": plan_pin(plan), "trace_plan": plan, "metrics": expected,
        "parent_checkpoint_sha256": historical.BEST, "tokenizer_sha256": historical.TOKENIZER,
        "data_manifest_sha256": historical.DATA, "context": 384, "device": "cpu", "dtype": "float32",
        "tokenizer_runtime_version": runtime[0], "tokenizer_vocab_size": runtime[1],
        "optimizer": deepcopy(OPTIMIZER), "lr_schedule": deepcopy(LR),
        "per_update_lr": [step_lr(LR, pilot.STEPS, i+1) for i in range(pilot.STEPS)],
        "optimizer_spec_status": "PROPOSED_NOT_APPROVED",
        "training_admission": "NOT_AUTHORIZED"}
    return {**contract, "contract_sha256": pilot.digest(contract)}


def verify_trace_contract(contract, trace_events, *, expected_contract_sha256):
    """Validate trace against an independently pinned prospective contract.

    Does not authenticate the trace writer, initial weights, seed application,
    actual optimizer options, or training permission.
    """
    from sagallm.curriculum_update_trace import replay
    body = {k:v for k,v in contract.items() if k != "contract_sha256"}
    require(pilot.digest(body) == contract["contract_sha256"] == expected_contract_sha256,
            "Execution contract digest drift")
    require(contract["training_admission"] == "NOT_AUTHORIZED"
            and contract["optimizer"] == OPTIMIZER and contract["lr_schedule"] == LR
            and contract["trace_plan_sha256"] == plan_pin(contract["trace_plan"])
            and len(contract["trace_plan"]) == len(contract["per_update_lr"]) == pilot.STEPS
            and contract["per_update_lr"] == [step_lr(LR,pilot.STEPS,i+1) for i in range(pilot.STEPS)],
            "Execution contract settings drift")
    result = replay(trace_events, contract["trace_plan"])
    for e in trace_events:
        if e["kind"] == "intent":
            p = e["payload"]
            require(p["lr"] == contract["per_update_lr"][p["update"]], "Contract learning rate drift")
    return {**result, "contract_sha256": expected_contract_sha256,
            "actual_optimizer_options_verified": False, "initial_checkpoint_loaded": False}


def build(args):
    captured = {}
    def collect(seed, arms, raw_index, raw):
        require(seed not in captured and set(arms) == set(ARMS), "Schedule capture drift")
        captured[seed] = (arms, raw_index, raw)
    replay = matched.build(args, collect=collect)
    verify_d3(args.matched, replay)
    # The prior bound report is already replayed by d3. Reuse its pin for
    # the flat original-control mapping via the existing verifier.
    bound = inputs.build(args)
    require(list(captured) == list(pilot.SEEDS), "Captured seed coverage drift")
    original = {r["seed"]:r["control_mapping_sha256"] for r in bound["prospective_schedules"]}
    contracts = []
    for source in replay["results"]:
        seed = source["seed"]
        arms, raw_index, raw = captured[seed]
        for arm in ARMS:
            contracts.append(bind_arm(seed, arm, arms[arm], raw_index, raw, source, original[seed]))
    require(len(contracts)==9 and len({c["contract_sha256"] for c in contracts})==9,
            "Contract coverage drift")
    return {"schema": "sagallm-curriculum-execution-contract-v1",
        "status": "PROSPECTIVE_CONTRACTS_BLOCKED",
        "source": {"run_id": RUN, "artifact_id": ARTIFACT, "zip_sha256": ZIP, "report_sha256": REPORT},
        "membership_sha256": rights.MEMBERSHIP, "contracts": contracts,
        "frozen_parent_baseline": {"checkpoint_sha256": historical.BEST, "optimizer_updates": 0,
            "evaluation": "NOT_RUN"},
        "optimizer_proposal": "HISTORICAL_LR_AND_WEIGHT_DECAY_NOT_APPROVED_FOR_PILOT",
        "row_count_matched": False, "compute_matched": "NOT_ESTABLISHED",
        "validation_protocol": "NOT_FROZEN", "test_protocol": "NOT_FROZEN",
        "environment_lock": "NOT_ESTABLISHED", "trusted_review_authorization": "NOT_ESTABLISHED",
        "training_admission": "NOT_AUTHORIZED", "training_performed": False,
        "weights_loaded": False, "test_tokenization_or_scoring": False,
        "java_executed": False, "dataset_published": False, "independent_evaluation": "NOT_RUN",
        "model_selection_permitted": False, "issue_22": "OPEN_NOT_RESOLVED"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","provenance","reference","boundary","repo","readiness","pilot",
                 "parent","bound","feasibility","matched"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-executable", action="store_true")
    a = p.parse_args()
    if a.require_executable:
        raise SystemExit("Execution contract BLOCKED: training not authorized")
    report = build(a)
    with a.output.open("xb") as f:
        f.write(pilot.serialized(report))
    print("BLOCKED prospective contracts:", len(report["contracts"]))


if __name__ == "__main__":
    main()
