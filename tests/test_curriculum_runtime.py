"""Runtime guard tests only on independently regenerated synthetic weights."""
from copy import deepcopy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import (RuntimeGuard, SCHEMA, environment, seed_state,
    model_snapshot, profile_pin, contract_digest)
from sagallm.curriculum_update_trace import (CurriculumUpdateTrace, prepared_entry,
    traced_update, verify_trace)
from scripts.audit_curriculum_execution_contract import OPTIMIZER


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        old_rng=random.getstate()
        old_torch=torch.get_rng_state()
        old_det=torch.are_deterministic_algorithms_enabled()
        old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
        old_precision=torch.get_float32_matmul_precision()
        old_dtype=torch.get_default_dtype()
        self.addCleanup(random.setstate,old_rng)
        self.addCleanup(torch.set_rng_state,old_torch)
        self.addCleanup(torch.use_deterministic_algorithms,old_det,warn_only=old_warn)
        self.addCleanup(torch.set_float32_matmul_precision,old_precision)
        self.addCleanup(torch.set_default_dtype,old_dtype)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.set_default_dtype(torch.float32)
        cfg=ModelConfig(vocab_size=32,hidden_size=16,num_layers=1,num_heads=2,
            num_kv_heads=1,intermediate_size=32,max_position_embeddings=16)
        torch.manual_seed(71)
        reference=SagaTransformer(cfg)
        initial=model_snapshot(reference)
        torch.manual_seed(71)
        self.model=SagaTransformer(cfg)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=0.00004,
            betas=(0.9,0.999),eps=1e-8,weight_decay=0.01,amsgrad=False,
            maximize=False,foreach=False,fused=False,capturable=False,differentiable=False)
        self.rows=[{"x":torch.tensor([1,4,5]),"y":torch.tensor([-100,5,2]),
                    "response_tokens":2}]
        self.hashes=["a"*64]
        entry,_=prepared_entry(self.rows,self.hashes,4)
        self.contract={"seed":17,"arm":"synthetic","context":16,"device":"cpu",
            "dtype":"float32","tokenizer_vocab_size":32,"optimizer":deepcopy(OPTIMIZER),
            "per_update_lr":[0.00004],"trace_plan":[entry],"training_admission":"NOT_AUTHORIZED"}
        self.contract["contract_sha256"]=contract_digest(self.contract)
        self.profile={"schema":SCHEMA,"contract_sha256":self.contract["contract_sha256"],
            "environment":environment(),"initial_model":initial,
            "rng":seed_state(17),"scope":"SYNTHETIC_ONLY"}
        self.pin=profile_pin(self.profile)
        torch.manual_seed(17)
        random.seed(17)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"trace.jsonl"

    def guard(self):
        return RuntimeGuard(self.model,self.opt,self.contract,self.profile,
            expected_contract_sha256=self.contract["contract_sha256"],
            expected_profile_sha256=self.pin)

    def trace(self):
        return CurriculumUpdateTrace(self.path,self.contract["trace_plan"],
            contract_sha256=self.contract["contract_sha256"],expected_lrs=self.contract["per_update_lr"],
            runtime_sha256=self.pin)

    def test_guarded_synthetic_update_and_replay(self):
        guard=self.guard()
        with self.trace() as trace:
            result=traced_update(self.model,self.opt,trace,self.rows,self.hashes,runtime_guard=guard)
            self.assertEqual(result["optimizer_returns"],1)
            self.assertEqual(trace.events[-1]["payload"]["model_state_sha256"],guard.state_sha256)
            self.assertEqual(trace.events[-1]["payload"]["optimizer_state_sha256"],guard.optimizer_sha256)
            trace.stop()
        self.assertEqual(guard.next_update,1)
        self.assertNotEqual(guard.state_sha256,self.profile["initial_model"]["state_sha256"])
        self.assertFalse(guard.initial_report["historical_checkpoint_loaded"])
        result=verify_trace(self.path,self.contract["trace_plan"],
            contract_sha256=self.contract["contract_sha256"],
            expected_lrs=self.contract["per_update_lr"],runtime_sha256=self.pin)
        self.assertEqual(result["stop_reason"],"PLAN_COMPLETE")
        with self.assertRaisesRegex(ValueError,"header drift"):
            verify_trace(self.path,self.contract["trace_plan"],
                contract_sha256=self.contract["contract_sha256"],
                expected_lrs=self.contract["per_update_lr"],runtime_sha256="0"*64)

    def test_initial_weight_drift(self):
        with torch.no_grad():
            next(self.model.parameters()).view(-1)[0]+=1
        with self.assertRaisesRegex(ValueError,"Initial model state"):
            self.guard()

    def test_initial_rng_drift(self):
        torch.rand(1)
        with self.assertRaisesRegex(ValueError,"Initial RNG drift"):
            self.guard()

    def test_environment_and_profile_drift(self):
        self.profile["environment"]["torch"]="wrong"
        with self.assertRaisesRegex(ValueError,"profile digest"):
            self.guard()
        self.pin=profile_pin(self.profile)
        with self.assertRaisesRegex(ValueError,"environment drift"):
            self.guard()

    def test_optimizer_option_and_order_drift(self):
        g=self.opt.param_groups[0]
        g["weight_decay"]=0.02
        with self.assertRaisesRegex(ValueError,"option drift"):
            self.guard()
        g["weight_decay"]=0.01
        g["params"].reverse()
        with self.assertRaisesRegex(ValueError,"order/identity"):
            self.guard()

    def test_guard_required_and_mutation_before_forward(self):
        guard=self.guard()
        with self.trace() as trace:
            with patch.object(self.model,"forward",side_effect=AssertionError("unexpected forward")):
                with self.assertRaisesRegex(ValueError,"guard binding"):
                    traced_update(self.model,self.opt,trace,self.rows,self.hashes)
                with torch.no_grad():
                    next(self.model.parameters()).view(-1)[0]+=1
                with self.assertRaisesRegex(ValueError,"Model state drift"):
                    traced_update(self.model,self.opt,trace,self.rows,self.hashes,runtime_guard=guard)
            self.assertEqual(len(trace.events),1)

    def test_moment_mutation_between_updates_rejected(self):
        entry,_=prepared_entry(self.rows,["b"*64],4)
        self.contract["trace_plan"].append(entry)
        self.contract["per_update_lr"].append(0.00004)
        self.contract["contract_sha256"]=contract_digest(self.contract)
        self.profile["contract_sha256"]=self.contract["contract_sha256"]
        self.pin=profile_pin(self.profile)
        guard=self.guard()
        with self.trace() as trace:
            traced_update(self.model,self.opt,trace,self.rows,self.hashes,runtime_guard=guard)
            with torch.no_grad():
                self.opt.state[next(self.model.parameters())]["exp_avg"].view(-1)[0]+=1
            with patch.object(self.model,"forward",side_effect=AssertionError("unexpected forward")):
                with self.assertRaisesRegex(ValueError,"moment state drift"):
                    traced_update(self.model,self.opt,trace,self.rows,["b"*64],runtime_guard=guard)
            self.assertEqual(trace.stop()["optimizer_returns"],1)

    def test_optimizer_mutation_after_forward_rejected_before_step(self):
        guard=self.guard()
        original=self.model.forward
        def mutate(x):
            self.opt.param_groups[0]["eps"]=1e-7
            return original(x)
        with self.trace() as trace:
            with patch.object(self.model,"forward",side_effect=mutate):
                with patch.object(self.opt,"step",side_effect=AssertionError("unexpected step")):
                    with self.assertRaisesRegex(ValueError,"option drift"):
                        traced_update(self.model,self.opt,trace,self.rows,self.hashes,runtime_guard=guard)
            self.assertTrue(guard.poisoned)
        result=verify_trace(self.path,self.contract["trace_plan"],
            contract_sha256=self.contract["contract_sha256"],
            expected_lrs=self.contract["per_update_lr"],runtime_sha256=self.pin)
        self.assertEqual(result["optimizer_returns"],0)
        self.assertEqual(result["stop_reason"],"BEFORE_OPTIMIZER_FAILURE")


if __name__=="__main__":
    unittest.main()
