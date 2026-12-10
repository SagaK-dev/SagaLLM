"""Exercise training-loop and checkpoint paths only with internal synthetic fixtures."""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import (RuntimeGuard, SCHEMA, environment, seed_state,
    model_snapshot, contract_digest, profile_pin)
from sagallm.curriculum_update_trace import prepared_entry
from sagallm.curriculum_pilot_engine import execute_synthetic
from sagallm.curriculum_production_adapter import run_production_curriculum, TrainingNotAuthorized
from scripts import audit_curriculum_integrated_rehearsal as fixture
from scripts.audit_curriculum_execution_contract import OPTIMIZER


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.old_rng=torch.get_rng_state()
        self.old_py=random.getstate()
        self.old_det=torch.are_deterministic_algorithms_enabled()
        self.old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
        self.old_precision=torch.get_float32_matmul_precision()
        self.addCleanup(self.restore)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        self.groups,self.hashes=fixture.fixtures(17)
        self.val,self.val_hashes=map(list,zip(*fixture.evaluation_rows("synthetic-validation")))
        torch.manual_seed(71)
        expected=model_snapshot(SagaTransformer(fixture.CFG))
        torch.manual_seed(71)
        self.model=SagaTransformer(fixture.CFG)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=0.00004,betas=(0.9,0.999),
            eps=1e-8,weight_decay=0.01,amsgrad=False,maximize=False,foreach=False,
            fused=False,capturable=False,differentiable=False)
        plan=[prepared_entry(r,h,4)[0] for r,h in zip(self.groups,self.hashes)]
        c={"seed":17,"arm":"synthetic","context":16,"device":"cpu","dtype":"float32",
            "tokenizer_vocab_size":32,"optimizer":deepcopy(OPTIMIZER),
            "per_update_lr":[0.00004]*64,"trace_plan":plan,"training_admission":"NOT_AUTHORIZED"}
        c["contract_sha256"]=contract_digest(c)
        p={"schema":SCHEMA,"contract_sha256":c["contract_sha256"],"environment":environment(),
            "initial_model":expected,"rng":seed_state(17),"scope":"SYNTHETIC_ONLY"}
        torch.manual_seed(17);random.seed(17)
        self.guard=RuntimeGuard(self.model,self.opt,c,p,expected_contract_sha256=c["contract_sha256"],
                                expected_profile_sha256=profile_pin(p))

    def restore(self):
        torch.set_rng_state(self.old_rng);random.setstate(self.old_py)
        torch.use_deterministic_algorithms(self.old_det,warn_only=self.old_warn)
        torch.set_float32_matmul_precision(self.old_precision)

    def run_engine(self,path):
        return execute_synthetic(self.model,self.opt,self.guard,self.groups,self.hashes,
                                 self.val,self.val_hashes,path)

    def test_complete_64_step_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run"
            r=self.run_engine(p)
            self.assertEqual(r["journal"]["optimizer_returns"],64)
            self.assertEqual([x["step"] for x in r["validation"]],[0,16,32,48,64])
            self.assertEqual(len(list(p.glob("step-*.pt"))),5)
            self.assertEqual(json.loads((p/"complete.json").read_bytes()),r)
            self.assertFalse((p/"failed.json").exists())
            self.assertFalse(r["resume_supported"])
            self.assertEqual(r["test_scoring"],"NOT_RUN")
            self.assertEqual(r["training_admission"],"NOT_AUTHORIZED")
            with self.assertRaisesRegex(ValueError,"fresh synthetic"):
                self.run_engine(p)

    def test_plan_mutation_rejected_before_output(self):
        self.groups[0][0]["x"][1]=31
        # Guarantee a mutation regardless of fixture token value.
        self.groups[0][0]["x"][1]=0
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run"
            with self.assertRaisesRegex(ValueError,"plan drift"):
                self.run_engine(p)
            self.assertFalse(p.exists())

    def test_failure_marks_incomplete_never_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run"
            with patch.object(self.opt,"step",side_effect=RuntimeError("fixture injected")):
                with self.assertRaisesRegex(RuntimeError,"fixture injected"):
                    self.run_engine(p)
            self.assertTrue(self.guard.poisoned)
            self.assertFalse((p/"complete.json").exists())
            self.assertEqual(json.loads((p/"failed.json").read_bytes())["status"],"INCOMPLETE_DO_NOT_RESUME")
            with self.assertRaisesRegex(ValueError,"fresh synthetic"):
                self.run_engine(p)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run";p.mkdir()
            with self.assertRaises(FileExistsError):
                self.run_engine(p)
            self.assertEqual(list(p.iterdir()),[])

    def test_production_adapter_stays_deny_first(self):
        class Trap:
            def __fspath__(self):
                raise AssertionError("input accessed")
        with self.assertRaises(TrainingNotAuthorized):
            run_production_curriculum(contract_path=Trap(),checkpoint_path=Trap(),
                dataset_path=Trap(),profile_path=Trap(),grant_path=Trap(),output_path=Trap())


if __name__=="__main__":
    unittest.main()
