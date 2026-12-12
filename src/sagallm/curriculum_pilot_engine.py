"""Guarded training loop for synthetic tests and separately enrolled sessions.

The synthetic RuntimeGuard never authorizes a production update.
"""
from io import BytesIO
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .curriculum_runtime import (RuntimeGuard, model_snapshot, current_rng, optimizer_state_pin, environment,
    contract_digest, profile_pin, check_optimizer)
from .curriculum_update_trace import (CurriculumUpdateTrace, traced_update,
    prepared_entry, verify_trace)
from .exposure_trace import canonical, digest, is_sha, require
from .java_instruction_sft import pack

VALIDATION_STEPS=(0,16,32,48,64)


def score_validation(model, rows, *, before_batch=None):
    """Token-weighted cross entropy; never changes training RNG or parameters."""
    require(type(rows) is list and 0<len(rows)<=228,"Invalid validation coverage")
    before=model_snapshot(model)
    rng=current_rng()
    total=0.0; count=0
    model.eval()
    try:
        with torch.inference_mode():
            for i in range(0,len(rows),4):
                if before_batch is not None:
                    before_batch(i//4)
                batch=rows[i:i+4]
                for row in batch:
                    x,y=row["x"],row["y"]
                    require(x.dtype==y.dtype==torch.long and x.ndim==y.ndim==1
                            and x.shape==y.shape and 0<x.numel()<=model.config.max_position_embeddings
                            and x.device.type==y.device.type=="cpu",
                            "Invalid validation row")
                    n=int((y!=-100).sum())
                    require(n==row["response_tokens"] and n>0
                            and bool((y[:-n]==-100).all()) and bool((y[-n:]!=-100).all())
                            and int(y[-1])==2 and int(x[0])==1
                            and bool(((x>=0)&(x<model.config.vocab_size)).all())
                            and bool(((y==-100)|((y>=0)&(y<model.config.vocab_size))).all())
                            and bool((y[:-1][y[:-1]!=-100]==x[1:][y[:-1]!=-100]).all()),
                            "Invalid validation mask or token identity")
                x,y=pack(batch)
                loss=F.cross_entropy(model(x).logits.reshape(-1,model.config.vocab_size),
                    y.reshape(-1),ignore_index=-100,reduction="sum")
                require(bool(torch.isfinite(loss)),"Nonfinite validation loss")
                total+=float(loss)
                count+=int((y!=-100).sum())
    finally:
        model.train()
    require(count>0 and math.isfinite(total) and before==model_snapshot(model)
            and rng==current_rng(),"Validation modified runtime or invalid loss")
    return {"loss":total/count,"supervised_tokens":count}


def write_exclusive(path, raw):
    """Exclusive durable file; incomplete directory is never a resumable run."""
    with Path(path).open("xb") as handle:
        require(handle.write(raw)==len(raw),"Short output write")
        handle.flush()
        os.fsync(handle.fileno())


def snapshot_checkpoint(model, guard, step, path):
    """Model tensors only, no optimizer/RNG resume state."""
    snap=model_snapshot(model)
    require(step==guard.next_update and snap["state_sha256"]==guard.state_sha256,
            "Checkpoint/update binding drift")
    from .curriculum_production_runtime import EnrolledProductionGuard
    production=type(guard) is EnrolledProductionGuard
    payload={"schema":("sagallm-curriculum-production-checkpoint-v1" if production else "sagallm-curriculum-synthetic-checkpoint-v1"),
             "config":snap["config"],"model":model.state_dict(),
             "step":step,"contract_sha256":guard.contract_sha256,
             "runtime_sha256":guard.profile_sha256,"model_state_sha256":snap["state_sha256"]}
    if production:
        payload["reservation_sha256"]=guard.reservation_sha256
    buf=BytesIO()
    torch.save(payload,buf)
    raw=buf.getvalue()
    # Verify the same bytes before persistence, without restoring optimizer or RNG.
    loaded=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    require(loaded["step"]==step and set(loaded["model"])==set(payload["model"])
            and all(torch.equal(t.view(torch.int32),loaded["model"][k].view(torch.int32))
                    for k,t in payload["model"].items()),"Checkpoint roundtrip drift")
    write_exclusive(path,raw)
    return {"filename":Path(path).name,"sha256":digest(raw),"state_sha256":snap["state_sha256"]}


def validation_pin(rows,hashes):
    require(len(rows)==len(hashes)>0,"Validation coverage drift")
    return digest(canonical([{"id":h,"x":r["x"].tolist(),"y":r["y"].tolist(),
                              "response_tokens":r["response_tokens"]}
                             for h,r in zip(hashes,rows)]))


def execute_synthetic(model, optimizer, guard, groups, hashes, validation,
                      validation_hashes, output, *, lifecycle=None, lifecycle_report=None):
    """Full 64-step engine, with validation snapshots and fail-closed stops.

    Only internally generated synthetic fixture data may be used in CI.
    The caller owns fixtures; this is not a sandbox or authorization token.
    No TEST input, resume, publication or production input loader is exposed.
    """
    require(type(guard) is RuntimeGuard and guard.contract["arm"]=="synthetic"
            and guard.profile["scope"]=="SYNTHETIC_ONLY" and guard.next_update==0
            and not guard.poisoned,"Only fresh synthetic runtime permitted")
    return _execute(model,optimizer,guard,groups,hashes,validation,validation_hashes,output,
                    lifecycle=lifecycle,lifecycle_report=lifecycle_report)


def execute_enrolled(model,optimizer,guard,groups,hashes,validation,validation_hashes,output):
    from .curriculum_production_runtime import EnrolledProductionGuard
    require(type(guard) is EnrolledProductionGuard,"Expected enrolled production guard")
    guard.verify_binding()
    require(len(validation)==228 and validation_pin(validation,validation_hashes)==
            guard.session.request["validation_tensor_sha256"],"Approved Validation tensor drift")
    return _execute(model,optimizer,guard,groups,hashes,validation,validation_hashes,output,
                    lifecycle=guard.session.check,lifecycle_report=guard.session.report)


def _execute(model,optimizer,guard,groups,hashes,validation,validation_hashes,output,
             *,lifecycle=None,lifecycle_report=None):
    from .curriculum_production_runtime import EnrolledProductionGuard, hardware_pin
    production=type(guard) is EnrolledProductionGuard
    require(production or type(guard) is RuntimeGuard,"Unknown runtime guard")
    reservation=guard.reservation_sha256 if production else None
    admission="SCOPED_GRANT_VERIFIED_LOCALLY" if production else "NOT_AUTHORIZED"
    require(model is guard.model and optimizer is guard.optimizer,"Engine runtime identity drift")
    guard.check(model,optimizer,0,before_forward=True)
    require((lifecycle is None)==(lifecycle_report is None),"Incomplete lifecycle binding")
    c=guard.contract
    require(len(groups)==len(hashes)==len(c["trace_plan"])==64,
            "Expected complete 64-update plan")
    plan=c["trace_plan"]
    # Validate all packed inputs before first forward or output creation.
    require([prepared_entry(r,h,e["microbatch_size"])[0]
             for r,h,e in zip(groups,hashes,plan)]==plan,"Prepared update plan drift")
    train_ids={h for group in hashes for h in group}
    require(len(validation)==len(validation_hashes)>0 and len(set(validation_hashes))==len(validation)
            and all(is_sha(h) for h in validation_hashes)
            and not train_ids.intersection(validation_hashes),"Validation membership collision")
    # Bind exact evaluation tensors, not just caller-provided row labels.
    val_pin=validation_pin(validation,validation_hashes)
    if lifecycle is not None:
        lifecycle("before_output",0)
    def check_stage(stage,step):
        if lifecycle is not None:
            lifecycle(stage,step)
        require(validation_pin(validation,validation_hashes)==val_pin,
                "Validation tensor drift")
    output=Path(output)
    output.mkdir(mode=0o700)
    records=[]
    def boundary(step):
        require(not guard.poisoned and step==guard.next_update
                and contract_digest(c)==guard.contract_sha256 and profile_pin(guard.profile)==guard.profile_sha256
                and environment()==guard.profile["environment"] and current_rng()==guard.profile["rng"]
                and model_snapshot(model)["state_sha256"]==guard.state_sha256
                and optimizer_state_pin(model,optimizer,step)==guard.optimizer_sha256,
                "Engine boundary state drift")
        check_optimizer(model,optimizer,c["optimizer"],c["per_update_lr"][min(step,63)],fresh=(step==0))
        if production:
            guard.verify_binding()
            require(hardware_pin()==guard.profile["hardware_sha256"],"Production hardware drift")
    def validate(step):
        check_stage("before_validation",step)
        boundary(step)
        values=score_validation(model,validation,before_batch=(
            lambda _: guard.session.check("before_validation_batch",step)) if production else None)
        check_stage("before_checkpoint",step)
        boundary(step)
        checkpoint=snapshot_checkpoint(model,guard,step,output/f"step-{step:02d}.pt")
        records.append({"step":step,**values,"checkpoint":checkpoint})
    complete = output / "complete.json"
    published = None
    try:
        validate(0)
        with CurriculumUpdateTrace(output/"updates.jsonl",plan,
                contract_sha256=guard.contract_sha256,expected_lrs=c["per_update_lr"],
                runtime_sha256=guard.profile_sha256,reservation_sha256=reservation) as trace:
            for i,(rows,ids) in enumerate(zip(groups,hashes)):
                traced_update(model,optimizer,trace,rows,ids,runtime_guard=guard,
                              lifecycle_check=check_stage if lifecycle is not None else None)
                if i+1 in VALIDATION_STEPS:
                    validate(i+1)
            trace.stop()
        receipts={0:guard.profile["initial_model"]["state_sha256"]}
        receipts.update({e["payload"]["optimizer_returns"]:e["payload"]["model_state_sha256"]
                         for e in trace.events if e["kind"]=="optimizer_returned"})
        require(all(r["checkpoint"]["state_sha256"]==receipts[r["step"]] for r in records),
                "Checkpoint/journal receipt drift")
        journal=verify_trace(output/"updates.jsonl",plan,
            contract_sha256=guard.contract_sha256,expected_lrs=c["per_update_lr"],
            runtime_sha256=guard.profile_sha256,reservation_sha256=reservation)
        require(journal["optimizer_returns"]==64 and journal["stop_reason"]=="PLAN_COMPLETE"
                and [r["step"] for r in records]==list(VALIDATION_STEPS)
                and guard.next_update==64
                and optimizer_state_pin(model,optimizer,64)==guard.optimizer_sha256,
                "Incomplete engine result")
        for r in records:
            p=output/r["checkpoint"]["filename"]
            require(digest(p.read_bytes())==r["checkpoint"]["sha256"],"Saved checkpoint drift")
        check_stage("before_completion",64)
        boundary(64)
        selected=min(records,key=lambda r:(r["loss"],r["step"]))
        report={"schema":("sagallm-curriculum-production-engine-v1" if production else "sagallm-curriculum-synthetic-engine-v1"),
                "status":"PRODUCTION_COMPLETE" if production else "SYNTHETIC_COMPLETE","contract_sha256":guard.contract_sha256,
                "validation_tensor_sha256":val_pin,"validation":records,"selected":selected,
                "journal":journal,"resume_supported":False,"test_scoring":"NOT_RUN",
                "production_training":production,"training_admission":admission}
        if lifecycle is not None:
            report["lifecycle_checked"]=True
            report["lifecycle"]=lifecycle_report()
        # Publish only a complete durable report, atomically and without
        # replacing any existing completion marker. No recovery/resume path.
        staged=output/".complete.pending"
        write_exclusive(staged,canonical(report)+b"\n")
        marker = staged.lstat()
        os.link(staged, complete)
        published = marker
        staged.unlink()
        fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return report
    except BaseException:
        # Never mark failed or partially written output complete; no automatic
        # retry/resume even if the last optimizer return appears successful.
        guard.poisoned=True
        try:
            # A collision or a later replacement belongs to another writer.
            if published is not None and os.path.samestat(published, complete.lstat()):
                complete.unlink()
        except OSError:
            pass
        try:
            write_exclusive(output/"failed.json",canonical({
                "status":"INCOMPLETE_DO_NOT_RESUME","observed_guard_updates":guard.next_update,
                "optimizer_outcome":"REQUIRES_TRACE_REVIEW","training_admission":admission})+b"\n")
        except OSError:
            pass
        raise
