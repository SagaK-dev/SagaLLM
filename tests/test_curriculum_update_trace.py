"""Synthetic CPU tests only; no historical model or real curriculum."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_update_trace import (CurriculumUpdateTrace, prepared_entry,
    traced_update, verify_trace, replay)
from sagallm.exposure_trace import canonical, digest, ZERO


class TraceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.model = SagaTransformer(ModelConfig(vocab_size=32, hidden_size=16,
            num_layers=1, num_heads=2, num_kv_heads=1, intermediate_size=32,
            max_position_embeddings=16))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"trace.jsonl"
        self.groups = []
        self.hashes = []
        for g, lengths in enumerate(([5, 8, 4, 7, 6, 3], [5, 7])):
            rows = []
            hashes = []
            for i, length in enumerate(lengths):
                ids = torch.randint(4, 32, (length+1,))
                ids[0], ids[-1] = 1, 2
                y = ids[1:].clone()
                y[:-2] = -100
                rows.append({"x": ids[:-1], "y": y, "response_tokens": 2})
                hashes.append(hashlib.sha256(f"fixture-{g}-{i}".encode()).hexdigest())
            self.groups.append(rows)
            self.hashes.append(hashes)
        self.plan = [prepared_entry(r, h, 4)[0] for r, h in zip(self.groups,self.hashes)]

    def update(self, trace, index=0, rows=None, hashes=None):
        return traced_update(self.model, self.opt, trace,
            self.groups[index] if rows is None else rows,
            self.hashes[index] if hashes is None else hashes)

    def test_two_real_synthetic_optimizer_returns_and_recount(self):
        with CurriculumUpdateTrace(self.path, self.plan) as trace:
            first = self.update(trace)
            self.assertEqual(first["optimizer_returns"], 1)
            self.assertEqual(first["microbatches"], 2)
            self.assertEqual(first["supervised_tokens"], 12)
            self.assertEqual(first["padded_positions"], 44)
            self.update(trace, 1)
            final = trace.stop()
            self.assertEqual(final["stop_reason"], "PLAN_COMPLETE")
            self.assertEqual(final["optimizer_returns"], 2)
            self.assertEqual(final["rows"], 8)
            self.assertEqual(final["supervised_tokens"], 16)
            self.assertEqual(final["microbatches"], 3)
            self.assertEqual(final["padded_positions"], 58)
            for p in self.model.parameters():
                self.assertEqual(int(self.opt.state[p]["step"]), 2)
        verified = verify_trace(self.path, self.plan)
        self.assertEqual(verified["tip_sha256"], final["tip_sha256"])
        self.assertFalse(verified["authenticated_attestation"])
        self.assertEqual(verified["training_admission"], "NOT_AUTHORIZED")
        self.assertNotIn(b"fixture-", self.path.read_bytes())
        self.assertEqual(verify_trace(self.path,self.plan,
            expected_sha256=verified["trace_sha256"]), verified)

    def test_substituted_tensor_and_order_fail_before_forward(self):
        with CurriculumUpdateTrace(self.path, self.plan) as trace:
            changed = deepcopy(self.groups[0])
            changed[0]["x"][1] = (int(changed[0]["x"][1])+1)%32
            with patch.object(self.model, "forward", side_effect=AssertionError("forward")):
                for rows, hashes in ((changed,self.hashes[0]),
                    (self.groups[0], list(reversed(self.hashes[0])))):
                    with self.assertRaisesRegex(ValueError, "differs from plan"):
                        self.update(trace, rows=rows, hashes=hashes)
            self.assertEqual(len(trace.events), 1)
            self.assertEqual(trace.stop()["stop_reason"], "EARLY_STOP")
        self.assertEqual(verify_trace(self.path,self.plan)["optimizer_returns"],0)

    def test_partial_backward_failure_does_not_count_update(self):
        forward = self.model.forward
        calls = 0
        def fail(x):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("fixture failure")
            return forward(x)
        with CurriculumUpdateTrace(self.path,self.plan) as trace:
            with patch.object(self.model,"forward",side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,"fixture failure"):
                    self.update(trace)
            with self.assertRaisesRegex(ValueError,"unavailable"):
                self.update(trace)
        result = verify_trace(self.path,self.plan)
        self.assertEqual(result["stop_reason"],"BEFORE_OPTIMIZER_FAILURE")
        self.assertEqual(result["optimizer_returns"],0)
        self.assertEqual(result["supervised_tokens"],0)
        self.assertEqual(result["pending_update"],0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_optimizer_exception_is_uncertain_even_after_mutation(self):
        step = self.opt.step
        def fail():
            step()
            raise RuntimeError("after mutation")
        with CurriculumUpdateTrace(self.path,self.plan) as trace:
            with patch.object(self.opt,"step",side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,"after mutation"):
                    self.update(trace)
        result = verify_trace(self.path,self.plan)
        self.assertEqual(result["stop_reason"],"OPTIMIZER_OUTCOME_UNCERTAIN")
        self.assertEqual(result["optimizer_returns"],0)
        self.assertEqual(result["pending_update"],0)
        self.assertTrue(any(int(s["step"])==1 for s in self.opt.state.values()))

    def test_optimizer_noop_return_not_counted(self):
        with CurriculumUpdateTrace(self.path,self.plan) as trace:
            with patch.object(self.opt,"step",return_value=None):
                with self.assertRaisesRegex(ValueError,"AdamW step counter drift"):
                    self.update(trace)
        result = verify_trace(self.path,self.plan)
        self.assertEqual(result["stop_reason"],"OPTIMIZER_OUTCOME_UNCERTAIN")
        self.assertEqual(result["optimizer_returns"],0)

    def test_actual_packing_drift_rejected(self):
        from sagallm.java_instruction_sft import pack
        def changed(rows):
            x,y = pack(rows)
            x[0,0] = 3
            return x,y
        with CurriculumUpdateTrace(self.path,self.plan) as trace:
            with patch("sagallm.curriculum_response_accumulation.pack",side_effect=changed):
                with self.assertRaisesRegex(ValueError,"pre-forward packed tensor drift"):
                    self.update(trace)
        self.assertEqual(verify_trace(self.path,self.plan)["optimizer_returns"],0)

    def test_replay_rejects_rehashed_plan_drift_and_missing_return(self):
        with CurriculumUpdateTrace(self.path,self.plan) as trace:
            self.update(trace)
            trace.stop()
            events = deepcopy(trace.events)
        def rechain(items):
            tip = ZERO
            for i,e in enumerate(items):
                e.update(seq=i,prev_sha256=tip)
                e.pop("event_sha256",None)
                e["event_sha256"]=digest(canonical(e))
                tip=e["event_sha256"]
            return items
        altered=deepcopy(events)
        altered[1]["payload"]["entry"]["supervised_tokens"]+=1
        with self.assertRaisesRegex(ValueError,"intent"):
            replay(rechain(altered),self.plan)
        with self.assertRaises(ValueError):
            replay(rechain(events[:3]+events[4:]),self.plan)
        with self.assertRaisesRegex(ValueError,"digest drift"):
            verify_trace(self.path,self.plan,expected_sha256="0"*64)
        with self.assertRaises(FileExistsError):
            CurriculumUpdateTrace(self.path,self.plan)

    def test_interrupted_trace_and_write_failure(self):
        with CurriculumUpdateTrace(self.path,self.plan) as trace:
            self.update(trace)
        self.assertEqual(verify_trace(self.path,self.plan)["status"],"INCOMPLETE_LOCAL_TRACE")
        other=Path(self.tmp.name)/"failed.jsonl"
        with CurriculumUpdateTrace(other,self.plan) as trace:
            original=trace.append
            def fail_return(kind,payload):
                if kind=="optimizer_returned":
                    trace.poisoned=True
                    raise OSError("fixture write failure")
                return original(kind,payload)
            # Use a fresh optimizer and a new journal. The failed write must
            # not invent a successful return or permit further updates.
            self.opt=torch.optim.AdamW(self.model.parameters(),lr=0.001)
            with patch.object(trace,"append",side_effect=fail_return):
                with self.assertRaises(OSError):
                    self.update(trace)
            self.assertTrue(trace.poisoned)
        result=verify_trace(other,self.plan)
        self.assertEqual(result["status"],"INCOMPLETE_LOCAL_TRACE")
        self.assertEqual(result["optimizer_returns"],0)
        self.assertEqual(result["pending_update"],0)

    def test_reservation_header_is_not_execution_authority(self):
        opts={"contract_sha256":"a"*64,"expected_lrs":[0.001]*len(self.plan),
              "runtime_sha256":"b"*64,"reservation_sha256":"c"*64}
        with CurriculumUpdateTrace(self.path,self.plan,**opts) as trace:
            self.assertEqual(trace.events[0]["payload"]["reservation_sha256"],"c"*64)
            trace.stop()
        result=verify_trace(self.path,self.plan,**opts)
        self.assertEqual(result["training_admission"],"RESERVATION_BOUND_NOT_AUTHENTICATED")
        self.assertFalse(result["authenticated_attestation"])
        self.assertEqual(result["optimizer_returns"],0)
        bad={**opts,"reservation_sha256":"d"*64}
        with self.assertRaisesRegex(ValueError,"header drift"):
            verify_trace(self.path,self.plan,**bad)

if __name__ == "__main__":
    unittest.main()
