"""Prospective variable-microbatch local journal; not an authorization path.

No CLI, dataset or checkpoint loader. Only synthetic tests call the adapter.
A local hash chain is not authenticated evidence of gradient influence.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import torch

from .curriculum_response_accumulation import backward_response_group, MAX_ROWS, MAX_CONTEXT
from .java_instruction_sft import pack
from .exposure_trace import canonical, digest, is_sha, tensor_sha, require, ZERO

SCHEMA = "sagallm-curriculum-update-trace-v1"
MAX_UPDATES = 64
MAX_BYTES = 2 * 1024 * 1024


def integer(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def plan_pin(plan):
    require(type(plan) is list and 1 <= len(plan) <= MAX_UPDATES, "Invalid trace plan")
    seen = set()
    for group in plan:
        require(type(group) is dict and set(group) == {
            "row_sha256", "encoded_group_sha256", "supervised_tokens",
            "sequence_positions", "microbatch_size", "padded_positions"}, "Invalid plan entry")
        hashes = group["row_sha256"]
        require(type(hashes) is list and 1 <= len(hashes) <= MAX_ROWS
                and all(is_sha(h) for h in hashes)
                and len(set(hashes)) == len(hashes) and not seen.intersection(hashes)
                and is_sha(group["encoded_group_sha256"]), "Invalid plan identity")
        seen.update(hashes)
        n = len(hashes)
        require(integer(group["microbatch_size"], 1, 4)
                and integer(group["supervised_tokens"], n, n * MAX_CONTEXT)
                and integer(group["sequence_positions"], group["supervised_tokens"], n * MAX_CONTEXT)
                and integer(group["padded_positions"], group["sequence_positions"], n * MAX_CONTEXT),
                "Invalid plan counts")
    return digest(canonical(plan))


def observe(x, y):
    return {"input_sha256": tensor_sha(x), "labels_sha256": tensor_sha(y),
            "shape": list(x.shape), "supervised_tokens": int((y != -100).sum())}


def prepared_entry(rows, row_hashes, microbatch_size):
    """Fingerprint current tensors in the exact d7 JSON representation."""
    require(type(rows) is list and type(row_hashes) is list
            and 1 <= len(rows) == len(row_hashes) <= MAX_ROWS
            and integer(microbatch_size, 1, 4), "Invalid prepared group")
    for row in rows:
        require(type(row) is dict and set(row) == {"x", "y", "response_tokens"},
                "Invalid prepared row")
        x, y = row["x"], row["y"]
        require(x.ndim == y.ndim == 1 and x.shape == y.shape
                and integer(x.numel(), 1, MAX_CONTEXT), "Invalid prepared shape")
        tensor_sha(x)
        tensor_sha(y)
        require(integer(row["response_tokens"], 1, x.numel())
                and int((y != -100).sum()) == row["response_tokens"],
                "Prepared response count drift")
    snapshot = [{"x": r["x"].tolist(), "y": r["y"].tolist()} for r in rows]
    packed = [observe(*pack(rows[i:i+microbatch_size]))
              for i in range(0, len(rows), microbatch_size)]
    entry = {"row_sha256": list(row_hashes), "encoded_group_sha256": digest(canonical(snapshot)),
             "supervised_tokens": sum(r["response_tokens"] for r in rows),
             "sequence_positions": sum(r["x"].numel() for r in rows),
             "microbatch_size": microbatch_size,
             "padded_positions": sum(b["shape"][0]*b["shape"][1] for b in packed)}
    return entry, packed


def valid_batches(batches, entry):
    n, size = len(entry["row_sha256"]), entry["microbatch_size"]
    require(type(batches) is list and len(batches) == (n+size-1)//size,
            "Microbatch count drift")
    for i, b in enumerate(batches):
        require(type(b) is dict and set(b) == {
            "input_sha256", "labels_sha256", "shape", "supervised_tokens"}
            and is_sha(b["input_sha256"]) and is_sha(b["labels_sha256"])
            and type(b["shape"]) is list and len(b["shape"]) == 2
            and integer(b["shape"][0], min(size, n-i*size), min(size, n-i*size))
            and integer(b["shape"][1], 1, MAX_CONTEXT)
            and integer(b["supervised_tokens"], b["shape"][0], b["shape"][0]*b["shape"][1]),
            "Invalid microbatch observation")
    require(sum(b["supervised_tokens"] for b in batches) == entry["supervised_tokens"]
            and sum(b["shape"][0]*b["shape"][1] for b in batches) == entry["padded_positions"],
            "Microbatch accounting drift")


def replay(events, plan, *, contract_sha256=None, expected_lrs=None, runtime_sha256=None,
           reservation_sha256=None):
    """Validate transition order and re-count only completed optimizer returns."""
    pin = plan_pin(plan)
    require((contract_sha256 is None and expected_lrs is None) or
            (is_sha(contract_sha256) and type(expected_lrs) is list
             and len(expected_lrs) == len(plan)
             and all(type(v) is float and math.isfinite(v) and v > 0 for v in expected_lrs)),
            "Invalid contract binding")
    require(runtime_sha256 is None or (is_sha(runtime_sha256) and is_sha(contract_sha256)),
            "Invalid runtime binding")
    require(reservation_sha256 is None or (is_sha(reservation_sha256) and is_sha(runtime_sha256)),
            "Invalid reservation binding")
    tip, pending, backward, completed, final = ZERO, None, None, 0, None
    counts = {"rows": 0, "supervised_tokens": 0, "microbatches": 0, "padded_positions": 0}
    require(1 <= len(events) <= 3*MAX_UPDATES+2, "Trace event bound")
    for seq, event in enumerate(events):
        require(type(event) is dict and set(event) == {
            "seq", "prev_sha256", "kind", "payload", "event_sha256"}
            and type(event["seq"]) is int and event["seq"] == seq
            and event["prev_sha256"] == tip and final is None, "Trace order drift")
        body = {k: v for k, v in event.items() if k != "event_sha256"}
        require(digest(canonical(body)) == event["event_sha256"], "Trace hash drift")
        kind, p = event["kind"], event["payload"]
        if seq == 0:
            header = {"schema": SCHEMA, "plan_sha256": pin, "training_admission": "NOT_AUTHORIZED"}
            if contract_sha256 is not None:
                header["contract_sha256"] = contract_sha256
            if runtime_sha256 is not None:
                header["runtime_sha256"] = runtime_sha256
            if reservation_sha256 is not None:
                header["reservation_sha256"]=reservation_sha256
                header["training_admission"]="RESERVATION_BOUND_NOT_AUTHENTICATED"
            require(kind == "header" and p == header, "Trace header drift")
        elif kind == "intent":
            require(pending is None and completed < len(plan)
                    and type(p) is dict and set(p) == {"update", "entry", "packed", "lr"}
                    and type(p["update"]) is int and p["update"] == completed
                    and canonical(p["entry"]) == canonical(plan[completed])
                    and type(p["lr"]) is float and math.isfinite(p["lr"]) and p["lr"] > 0,
                    "Unexpected update intent")
            if expected_lrs is not None:
                require(p["lr"] == expected_lrs[completed], "Contract learning rate drift")
            valid_batches(p["packed"], plan[completed])
            pending = event
        elif kind == "backward":
            require(pending is not None and backward is None
                    and type(p) is dict and set(p) == {"intent_sha256", "packed", "loss", "clip_norm"}
                    and p["intent_sha256"] == pending["event_sha256"]
                    and p["packed"] == pending["payload"]["packed"]
                    and all(type(p[k]) is float and math.isfinite(p[k]) and p[k]>=0
                            for k in ("loss", "clip_norm")), "Backward observation drift")
            backward = event
        elif kind == "optimizer_returned":
            keys = {"backward_sha256", "optimizer_returns", "adamw_step"}
            if runtime_sha256 is not None:
                keys |= {"model_state_sha256", "optimizer_state_sha256"}
            require(pending is not None and backward is not None
                    and type(p) is dict and set(p) == keys
                    and p["backward_sha256"] == backward["event_sha256"]
                    and integer(p["optimizer_returns"], completed+1, completed+1)
                    and integer(p["adamw_step"], completed+1, completed+1), "Unmatched optimizer return")
            if runtime_sha256 is not None:
                require(is_sha(p["model_state_sha256"]) and is_sha(p["optimizer_state_sha256"]),
                        "Runtime state digest drift")
            entry = plan[completed]
            counts["rows"] += len(entry["row_sha256"])
            counts["supervised_tokens"] += entry["supervised_tokens"]
            counts["microbatches"] += len(pending["payload"]["packed"])
            counts["padded_positions"] += entry["padded_positions"]
            completed += 1
            pending = backward = None
        elif kind == "stop":
            require(type(p) is dict and set(p) == {"reason", "optimizer_returns"}
                    and type(p["optimizer_returns"]) is int and p["optimizer_returns"] == completed,
                    "Stop accounting drift")
            reason = p["reason"]
            require((reason == "PLAN_COMPLETE" and pending is None and completed == len(plan))
                    or (reason == "EARLY_STOP" and pending is None and completed < len(plan))
                    or (reason == "BEFORE_OPTIMIZER_FAILURE" and pending is not None)
                    or (reason == "OPTIMIZER_OUTCOME_UNCERTAIN" and backward is not None),
                    "Invalid stop reason")
            final = reason
        else:
            raise ValueError("Unknown trace event")
        tip = event["event_sha256"]
    return {"status": "FINALIZED_LOCAL_TRACE" if final else "INCOMPLETE_LOCAL_TRACE",
            "plan_sha256": pin, "tip_sha256": tip, "optimizer_returns": completed,
            "pending_update": completed if pending is not None else None,
            "stop_reason": final, **counts, "authenticated_attestation": False,
            "historical_exposure_verified": False,
            "training_admission": "NOT_AUTHORIZED" if reservation_sha256 is None else "RESERVATION_BOUND_NOT_AUTHENTICATED",
            **({} if reservation_sha256 is None else {"reservation_sha256":reservation_sha256})}


class CurriculumUpdateTrace:
    def __init__(self, path, plan, *, contract_sha256=None, expected_lrs=None, runtime_sha256=None,
                 reservation_sha256=None):
        self.plan = deepcopy(plan)
        pin = plan_pin(self.plan)
        self.contract_sha256 = contract_sha256
        self.expected_lrs = deepcopy(expected_lrs)
        self.runtime_sha256 = runtime_sha256
        self.reservation_sha256 = reservation_sha256
        self.events = []
        self.poisoned = False
        self.handle = Path(path).open("xb")
        try:
            header = {"schema": SCHEMA, "plan_sha256": pin, "training_admission": "NOT_AUTHORIZED"}
            if contract_sha256 is not None:
                header["contract_sha256"] = contract_sha256
            if runtime_sha256 is not None:
                header["runtime_sha256"] = runtime_sha256
            if reservation_sha256 is not None:
                header["reservation_sha256"]=reservation_sha256
                header["training_admission"]="RESERVATION_BOUND_NOT_AUTHENTICATED"
            self.append("header", header)
        except BaseException:
            self.handle.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.close()

    def append(self, kind, payload):
        require(not self.poisoned, "Poisoned trace")
        body = {"seq": len(self.events), "prev_sha256":
                self.events[-1]["event_sha256"] if self.events else ZERO,
                "kind": kind, "payload": deepcopy(payload)}
        event = {**body, "event_sha256": digest(canonical(body))}
        summary = replay(self.events+[event], self.plan, contract_sha256=self.contract_sha256,
                         expected_lrs=self.expected_lrs, runtime_sha256=self.runtime_sha256,
                         reservation_sha256=self.reservation_sha256)
        raw = canonical(event)+b"\n"
        require(self.handle.tell()+len(raw) <= MAX_BYTES, "Trace size bound")
        try:
            require(self.handle.write(raw) == len(raw), "Short trace write")
            self.handle.flush()
            os.fsync(self.handle.fileno())
        except BaseException:
            self.poisoned = True
            raise
        self.events.append(event)
        return summary

    def stop(self):
        state = replay(self.events, self.plan, contract_sha256=self.contract_sha256,
                       expected_lrs=self.expected_lrs, runtime_sha256=self.runtime_sha256,
                         reservation_sha256=self.reservation_sha256)
        require(state["pending_update"] is None, "Cannot stop unresolved update")
        reason = "PLAN_COMPLETE" if state["optimizer_returns"] == len(self.plan) else "EARLY_STOP"
        return self.append("stop", {"reason": reason,
                                    "optimizer_returns": state["optimizer_returns"]})


def check_adamw_steps(optimizer, params, expected):
    for param in params:
        state = optimizer.state.get(param, {})
        if expected == 0 and not state:
            continue
        step = state.get("step")
        require(isinstance(step, torch.Tensor) and step.numel() == 1
                and float(step) == expected, "AdamW step counter drift")


def traced_update(model, optimizer, trace, rows, row_hashes, *, runtime_guard=None,
                  lifecycle_check=None):
    """Internal prospective adapter: no admission, checkpoint or dataset loading."""
    state = replay(trace.events, trace.plan, contract_sha256=trace.contract_sha256,
                   expected_lrs=trace.expected_lrs, runtime_sha256=trace.runtime_sha256,
                   reservation_sha256=trace.reservation_sha256)
    index = state["optimizer_returns"]
    require(not trace.poisoned and state["stop_reason"] is None
            and state["pending_update"] is None and index < len(trace.plan),
            "Trace unavailable for update")
    require((runtime_guard is None and trace.runtime_sha256 is None) or
            (runtime_guard is not None and trace.runtime_sha256 == runtime_guard.profile_sha256
             and trace.contract_sha256 == runtime_guard.contract_sha256
             and trace.plan == runtime_guard.contract["trace_plan"]
             and trace.expected_lrs == runtime_guard.contract["per_update_lr"]),
            "Runtime guard binding drift")
    if trace.reservation_sha256 is not None:
        from .curriculum_production_runtime import EnrolledProductionGuard
        require(type(runtime_guard) is EnrolledProductionGuard
                and runtime_guard.reservation_sha256==trace.reservation_sha256,
                "Production reservation/runtime binding drift")
    if lifecycle_check is not None:
        lifecycle_check("before_forward",index)
    if runtime_guard is not None:
        runtime_guard.check(model,optimizer,index,before_forward=True)
    expected = trace.plan[index]
    entry, predicted = prepared_entry(rows, row_hashes, expected["microbatch_size"])
    require(entry == expected, "Prepared group differs from plan")
    require(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1,
            "Expected one AdamW parameter group")
    params = list(model.parameters())
    actual = optimizer.param_groups[0]["params"]
    require(len(params) == len(actual) and {id(p) for p in params} == {id(p) for p in actual},
            "Optimizer parameter binding drift")
    require(params and all(p.requires_grad for p in params), "Expected trainable parameters")
    check_adamw_steps(optimizer, params, index)
    lr = optimizer.param_groups[0]["lr"]
    trace.append("intent", {"update": index, "entry": entry, "packed": predicted, "lr": lr})
    intent = trace.events[-1]["event_sha256"]
    observed = []
    stage = "BEFORE_OPTIMIZER_FAILURE"
    def capture(x, y):
        item = observe(x, y)
        require(len(observed)<len(predicted) and item == predicted[len(observed)],
                "Actual pre-forward packed tensor drift")
        observed.append(item)
        if trace.reservation_sha256 is not None:
            require(lifecycle_check is not None,"Production lifecycle missing")
            lifecycle_check("before_microbatch",index)
            runtime_guard.inspect_live(model,optimizer,index,before_forward=False)
    try:
        optimizer.zero_grad(set_to_none=True)
        result = backward_response_group(model, rows, expected_tokens=entry["supervised_tokens"],
            microbatch_size=entry["microbatch_size"], _observe_microbatch=capture)
        require(observed == predicted and result["microbatches"] == len(observed)
                and result["padded_positions"] == entry["padded_positions"]
                and result["optimizer_steps"] == 0, "Backward accounting drift")
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        trace.append("backward", {"intent_sha256": intent, "packed": observed,
            "loss": result["response_loss"], "clip_norm": float(norm)})
        require(optimizer.param_groups[0]["lr"] == lr, "Optimizer LR drift before step")
        if lifecycle_check is not None:
            lifecycle_check("before_optimizer",index)
        if runtime_guard is not None:
            runtime_guard.check(model,optimizer,index,before_forward=False)
        stage = "OPTIMIZER_OUTCOME_UNCERTAIN"
        optimizer.step()
        check_adamw_steps(optimizer, params, index+1)
        if lifecycle_check is not None:
            lifecycle_check("after_optimizer",index)
        receipt = runtime_guard.returned(model,optimizer,index) if runtime_guard is not None else {}
        return trace.append("optimizer_returned", {
            "backward_sha256": trace.events[-1]["event_sha256"],
            "optimizer_returns": index+1, "adamw_step": index+1, **receipt})
    except BaseException:
        if runtime_guard is not None:
            runtime_guard.poisoned = True
        if not trace.poisoned:
            try:
                trace.append("stop", {"reason": stage, "optimizer_returns": index})
            except BaseException:
                trace.poisoned = True
        model.zero_grad(set_to_none=True)
        raise


def verify_trace(path, plan, *, expected_sha256=None, contract_sha256=None, expected_lrs=None,
                 runtime_sha256=None, reservation_sha256=None):
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=MAX_BYTES,
            "Unsafe trace path")
    with p.open("rb") as f:
        raw = f.read(MAX_BYTES+1)
    require(len(raw)<=MAX_BYTES and raw.endswith(b"\n"), "Truncated or oversized trace")
    sha = digest(raw)
    require(expected_sha256 is None or sha == expected_sha256, "Trace file digest drift")
    events = []
    for line in raw.splitlines():
        obj = json.loads(line)
        require(line == canonical(obj), "Noncanonical trace line")
        events.append(obj)
    return {**replay(events, plan, contract_sha256=contract_sha256,
                     expected_lrs=expected_lrs, runtime_sha256=runtime_sha256,
                     reservation_sha256=reservation_sha256), "trace_sha256": sha}
