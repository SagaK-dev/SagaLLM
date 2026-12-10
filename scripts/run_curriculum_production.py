"""Run one exact enrolled 64-update experiment. Current release denies all runs.

No TEST scoring, resume, model promotion, remote download or mutable trust
configuration. A reviewed release enrollment and genuine signatures must
exist first. Use a protected, offline single-host deployment.
"""
import argparse
from pathlib import Path
import os
import stat

from sagallm.curriculum_production_enrollment import (require_enrollment,
    load_enrollment, DeploymentSession)
from sagallm.java_curriculum_review_signatures import read_json
from sagallm.curriculum_production_adapter import TrainingNotAuthorized
from sagallm.exposure_trace import require


def run(args):
    # No supplied file/path is accessed before the independent trust root.
    require_enrollment()
    enrollment=load_enrollment(args.enrollment)
    grant_doc=read_json(args.grant)
    require(type(grant_doc) is dict and set(grant_doc)=={"grant","envelope"},"Grant file drift")
    root=Path(__file__).resolve().parents[1]
    session=DeploymentSession(enrollment,grant_doc["grant"],grant_doc["envelope"],root=root)
    request=session.request
    from scripts import audit_curriculum_f5_evidence as f4
    from scripts import audit_curriculum_f6 as f6
    from scripts import audit_curriculum_wheel_lock as wheels
    from scripts import audit_curriculum_production_binding as binding
    from sagallm.curriculum_runtime import profile_pin
    from sagallm.curriculum_production_runtime import ProductionRuntimeGuard, EnrolledProductionGuard
    from sagallm.curriculum_pilot_engine import validation_pin, execute_enrolled
    from sagallm.java_instruction_sft import encode_row
    import torch
    import random

    # Exact archived wheel bytes; installed metadata is a separate check.
    pins=f4.read_bundle(args.f4)
    entries=wheels.inventory(args.wheelhouse)
    require(wheels.lock_text(entries).encode()==pins["requirements.lock"]
            and f6.serialized({"schema":"sagallm-prospective-wheel-lock-v1",
                "wheels":entries,"scope":"RESOLVED_PLATFORM_WHEELS_NOT_APPROVED_ENVIRONMENT"})==pins["wheels.json"]
            and f6.digest(pins["requirements.lock"])==request["wheel_lock_sha256"],
            "Enrolled wheel lock drift")
    wheels.verify_installed(entries)
    from sagallm.curriculum_platform_lock import verify_fresh
    verify_fresh(request["platform_measurement_sha256"])
    profile=read_json(args.profile)
    require(profile_pin(profile)==request["profile_sha256"],"Enrolled runtime profile drift")
    env=profile["environment"]
    require(env["torch_threads"]==env["torch_interop_threads"]==1
            and env["mkldnn_enabled"] is False,"Unsupported production runtime candidate")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    captured=[]
    def capture(model,opt,contract,parent,groups,hashes,val,val_ids,tok,approval,proposal):
        require(approval["request_sha256"]==request["approval_request_sha256"]
                and proposal["proposal_sha256"]==request["evaluation_proposal_sha256"]
                and contract["contract_sha256"]==request["contract_sha256"],"Enrolled experiment scope drift")
        session.verify()
        random.seed(contract["seed"]);torch.manual_seed(contract["seed"])
        ProductionRuntimeGuard(model,opt,contract,profile,
            expected_contract_sha256=request["contract_sha256"],
            expected_profile_sha256=request["profile_sha256"])
        # Validation encoding is performed only in the genuinely enrolled path.
        encoded=[]
        for row in val:
            item=encode_row(row,tok,384)
            require(item is not None,"Approved Validation overlength")
            encoded.append({k:item[k] for k in ("x","y","response_tokens")})
        require(len(encoded)==228 and validation_pin(encoded,val_ids)==request["validation_tensor_sha256"],
                "Enrolled Validation tensor drift")
        captured.append((model,opt,contract,groups,hashes,encoded,val_ids))
    report=binding.build(args,selected_contract_sha256=request["contract_sha256"],capture=capture)
    require(len(captured)==1 and report["prepared_groups"]==64 and report["production_optimizer_returns"]==0,
            "Selected contract preparation drift")
    model,opt,contract,groups,hashes,validation,val_ids=captured[0]
    output_root=Path(enrollment["output_root"])
    st=output_root.lstat()
    require(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode)==0o700
            and st.st_uid==os.geteuid(),"Unsafe enrolled output root")
    output=output_root/request["contract_sha256"]
    require(not output.exists() and not output.is_symlink(),"Output already exists")
    session.reserve()
    guard=EnrolledProductionGuard(model,opt,contract,profile,session=session)
    return execute_enrolled(model,opt,guard,groups,hashes,validation,val_ids,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("enrollment","grant","profile","rehearsal","contracts","refinement","parent","f4","wheelhouse"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    try:
        report=run(a)
    except TrainingNotAuthorized as exc:
        raise SystemExit(str(exc)) from exc
    print("Completed scoped production pilot:",report["contract_sha256"])

if __name__=="__main__":
    main()
