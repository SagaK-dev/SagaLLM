"""Run update-zero production guard checks against exact pinned f7 preparation.

Read-only parent restoration and TRAIN preparation; no forward, validation
encoding, real optimizer step or production grant reservation.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import random
from unittest.mock import patch

import torch

from sagallm.curriculum_production_runtime import (ProductionRuntimeGuard, SCHEMA,
    hardware_pin, hardware_record)
from sagallm.curriculum_runtime import (environment, seed_state, profile_pin, model_snapshot)
from sagallm.curriculum_production_adapter import TrainingNotAuthorized
from sagallm.model import SagaTransformer
from scripts import audit_curriculum_production_binding as binding
from scripts import audit_curriculum_f6 as f6
from scripts import audit_curriculum_pilot_design as pilot

F7_SIZE=10446
F7_SHA="bfe403bd85e76740ad78755aef392bf89ea8dddc2417e4de2b52fc9faf4cb15d"
F7_MEMBERS={
    "cross-run-drift.json":"d6f2bbcec498b1cf660dff51ebc1b7bf823951ff7fe4b9da79523c14ec9cfea2",
    "first-update-single.json":"3bf8a57e0b7534407cebe133a0d8ee5d9f540878c7b0c2c522feb6f241aabcf4",
    "first-update-two.json":"2961de11390851d10e766929f67e797758eb556687108b1619dab40b63da330e",
    "production-binding.json":"3bc77d4ab8607ffcf4d7a0d34ebb34242a8b84f4d2fbe252eb0ff03891e1b0eb",
}
F6_SUCCESS_SIZE=304674
F6_SUCCESS_SHA="b168df0338f04375f4337105da88d97a9a74239cdcb1b94a6e2780175d5ef35f"
F6_SUCCESS_MEMBERS={**f6.MEMBERS,
    "archived-rehearsal-audit.json":"0887fa440d77d16f0086343aaa4e1c19073fca105e01e43cf31298bac61c710d",
    "f6-audit.json":"2d1382af612650a19fed546a14e2036e9ba8c0baafe152b1c45ae34541f7bd62"}
require=f6.require

def build(args):
    previous=f6.read_bundle(args.f7,size=F7_SIZE,zip_sha=F7_SHA,members=F7_MEMBERS)
    old=f6.obj(previous["production-binding.json"])
    success=f6.read_bundle(args.f6_success,size=F6_SUCCESS_SIZE,zip_sha=F6_SUCCESS_SHA,
                           members=F6_SUCCESS_MEMBERS)
    comparison=f6.obj(success["f6-audit.json"])["fresh_hosted_comparison"]
    require(comparison["status"]=="EXACT_MATCH" and len(comparison["members"])==10
            and all(comparison["members"].values()),"Unexpected f6 success scope")
    drift=f6.obj(previous["cross-run-drift.json"])
    require(drift["status"]=="DRIFT_DETECTED" and drift["root_cause"]=="NOT_ESTABLISHED",
            "Prior drift evidence missing")
    records=[]
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    hw=hardware_record()
    def inspect(model,opt,c,parent):
        random.seed(c["seed"])
        torch.manual_seed(c["seed"])
        expected=next(r for r in old["contracts"] if r["contract_sha256"]==c["contract_sha256"])
        snap={k:parent[k] for k in ("config","parameter_count","state_sha256","topology_sha256")}
        require(expected["runtime_proposal"]["initial_model"]==snap,"Archived parent binding drift")
        # Observed profile, not an independently approved production profile.
        profile={"schema":SCHEMA,"scope":"PREPARATION_ONLY",
                 "contract_sha256":c["contract_sha256"],"parent_checkpoint_sha256":parent["checkpoint_sha256"],
                 "initial_model":snap,"environment":environment(),"rng":seed_state(c["seed"]),
                 "hardware_sha256":hardware_pin(),"training_admission":"NOT_AUTHORIZED"}
        guard=ProductionRuntimeGuard(model,opt,c,profile,
            expected_contract_sha256=expected["contract_sha256"],expected_profile_sha256=profile_pin(profile))
        receipt=guard.preflight()
        try:
            guard.check(model,opt,0,before_forward=True)
        except TrainingNotAuthorized:
            pass
        else:
            raise ValueError("Unauthorized production update admitted")
        # A modified live RNG or profile must fail the update-zero check.
        random.random()
        try:
            guard.preflight()
        except ValueError as exc:
            require("seed/RNG drift" in str(exc),"Wrong RNG rejection")
        else:
            raise ValueError("RNG mutation admitted")
        random.seed(c["seed"])
        guard.preflight()
        guard.profile["hardware_sha256"]="0"*64
        try:
            guard.preflight()
        except ValueError as exc:
            require("guard pin drift" in str(exc),"Wrong profile rejection")
        else:
            raise ValueError("Profile mutation admitted")
        guard.profile=deepcopy(profile)
        guard.preflight()
        require(model_snapshot(model)==snap and not opt.state,"Unexpected production mutation")
        records.append({"seed":c["seed"],"arm":c["arm"],"profile":profile,
                        "receipt":receipt,"update_denial":"PASS","approved_profile":"NOT_ESTABLISHED"})
    # Assert that even a programming regression cannot call historical forward
    # or AdamW.step in this read-only audit.
    with patch.object(SagaTransformer,"forward",side_effect=AssertionError("historical forward forbidden")),          patch.object(torch.optim.AdamW,"step",side_effect=AssertionError("historical optimizer forbidden")):
        result=binding.build(args,inspect_runtime=inspect)
    require(result["prepared_groups"]==old["prepared_groups"]==576 and len(records)==9
            and result["request_sha256"]==old["request_sha256"]
            and result["parent"]==old["parent"],"Production binding coverage drift")
    fields=("seed","arm","contract_sha256","schedule_sha256","trace_plan_sha256",
            "prepared_groups","prepared_rows","prepared_supervised_tokens","optimizer_returns",
            "observed_adamw_options","fresh_optimizer_state_sha256")
    require([{k:r[k] for k in fields} for r in result["contracts"]]==
            [{k:r[k] for k in fields} for r in old["contracts"]],"Production preparation changed")
    return {"schema":"sagallm-curriculum-f8-runtime-preflight-v1","source_f7":16379798660,
            "source_successful_replay":16379193500,"prior_failed_replay":16378175132,
            "request_sha256":old["request_sha256"],"prepared_groups":576,"runtime_guards":records,
            "hardware":hw,"historical_forward_performed":False,"production_optimizer_returns":0,
            "cross_run_reproducibility":"INTERMITTENT_MATCH_NOT_ESTABLISHED",
            "full_platform_lock":"NOT_ESTABLISHED","real_training":False,
            "training_admission":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("rehearsal","contracts","refinement","parent","f7","f6-success","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--require-executable",action="store_true")
    a=p.parse_args()
    if a.require_executable:
        raise SystemExit("f8 BLOCKED: production training not authorized")
    r=build(a)
    with a.output.open("xb") as f:f.write(pilot.serialized(r))
    print("Production update-zero guards verified:",len(r["runtime_guards"]))
if __name__=="__main__":
    main()
