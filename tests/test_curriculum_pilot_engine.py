"""Exercise training-loop and checkpoint paths only with internal synthetic fixtures."""
from copy import deepcopy
import json
import os
import base64
import subprocess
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
from sagallm import curriculum_signed_rehearsal as signed
from sagallm import curriculum_training_grant as grant_verifier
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

    def test_completion_collision_keeps_existing_marker(self):
        def concurrent_link(staged, target):
            target.write_bytes(b"another writer")
            raise FileExistsError(target)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run"
            with patch("sagallm.curriculum_pilot_engine.os.link", side_effect=concurrent_link):
                with self.assertRaises(FileExistsError):
                    self.run_engine(p)
            self.assertTrue(self.guard.poisoned)
            self.assertEqual((p / "complete.json").read_bytes(), b"another writer")
            self.assertEqual(json.loads((p / "failed.json").read_bytes())["status"],
                             "INCOMPLETE_DO_NOT_RESUME")

    def test_failed_directory_sync_removes_own_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run"
            complete = p / "complete.json"
            sync = os.fsync

            def fail_once(fd):
                if complete.exists():
                    raise OSError("directory sync failed")
                sync(fd)

            with patch("sagallm.curriculum_pilot_engine.os.fsync", side_effect=fail_once):
                with self.assertRaisesRegex(OSError, "directory sync failed"):
                    self.run_engine(p)
            self.assertFalse(complete.exists())
            self.assertTrue((p / "failed.json").exists())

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

    def signed_inputs(self,root):
        g=grant_verifier
        ledger=root/"ledger";ledger.mkdir(mode=0o700)
        keys={}
        for role in g.ROLES:
            key=root/(role+".pem")
            subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(key)],
                           check=True,capture_output=True)
            der=subprocess.check_output(["openssl","pkey","-in",str(key),"-pubout","-outform","DER"])
            keys[role]=base64.b64encode(der).decode("ascii")
        policy={"schema":g.POLICY_SCHEMA,"valid_from":"2026-12-01",
                "valid_until":"2026-12-31","keys":keys}
        pin=g.digest(g.canonical(policy))
        request=g.digest(g.canonical(signed.request_for(self.guard,self.val,self.val_hashes)))
        evidence={k:g.digest(("fixture-"+k).encode()) for k in g.EVIDENCE}
        grant={"schema":g.GRANT_SCHEMA,"request_sha256":request,
               "contract_sha256":self.guard.contract_sha256,"evidence":evidence,
               "valid_from":"2026-12-10","valid_until":"2026-12-12",
               "purpose":"ONE_PINNED_64_UPDATE_PILOT","decision":"APPROVE_EXACT_SCOPE"}
        sigs={}
        for role in g.ROLES:
            msg=root/(role+".msg")
            msg.write_bytes(g.signing_message(grant,pin,role))
            raw=subprocess.check_output(["openssl","pkeyutl","-sign","-rawin","-inkey",
                  str(root/(role+".pem")),"-in",str(msg)])
            sigs[role]=base64.b64encode(raw).decode("ascii")
        envelope={"policy_sha256":pin,"grant_sha256":g.digest(g.canonical(grant)),"signatures":sigs}
        return {"grant":grant,"envelope":envelope,"policy":policy,"ledger":ledger,
                "trusted_policy_sha256":pin,"expected_request_sha256":request,
                "expected_evidence":evidence}

    def run_signed(self,path,inputs,provider):
        return signed.execute_signed_rehearsal(self.model,self.opt,self.guard,self.groups,self.hashes,
            self.val,self.val_hashes,path,trusted_revocation_provider=provider,**inputs)

    @staticmethod
    def snapshot(*,revoked=None,today="2026-12-10"):
        g=grant_verifier
        r={"schema":"sagallm-curriculum-revocations-v1","as_of":today,
           "revoked_policies":[],"revoked_grants":[revoked] if revoked else []}
        return today,r,g.digest(g.canonical(r))

    def test_signed_complete_and_persisted_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=self.signed_inputs(root);p=root/"run"
            r=self.run_signed(p,inputs,self.snapshot)
            self.assertEqual(r["engine"]["journal"]["optimizer_returns"],64)
            self.assertEqual(r["checks"],{"before_output":1,"before_validation":5,
                "before_checkpoint":5,"before_forward":64,"before_optimizer":64,
                "after_optimizer":64,"before_completion":1})
            self.assertEqual(json.loads((p/"complete.json").read_bytes())["lifecycle"]["checks"],r["checks"])
            self.assertEqual(r["training_admission"],"NOT_AUTHORIZED")
            self.assertEqual(len(list(inputs["ledger"].iterdir())),1)

    def test_signed_revocation_before_first_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=self.signed_inputs(root);p=root/"run"
            calls=0
            def provider():
                nonlocal calls
                calls+=1
                return self.snapshot(revoked=inputs["envelope"]["grant_sha256"] if calls>=6 else None)
            with patch.object(self.opt,"step",side_effect=AssertionError("step forbidden")):
                with self.assertRaisesRegex(ValueError,"revoked"):
                    self.run_signed(p,inputs,provider)
            self.assertFalse((p/"complete.json").exists())
            self.assertTrue((p/"failed.json").exists())
            self.assertEqual(self.guard.next_update,0)
            self.assertTrue(self.guard.poisoned)
            self.assertEqual(len(list(inputs["ledger"].iterdir())),1)

    def test_signed_revocation_after_optimizer_is_uncertain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=self.signed_inputs(root);p=root/"run"
            calls=0
            def provider():
                nonlocal calls
                calls+=1
                return self.snapshot(revoked=inputs["envelope"]["grant_sha256"] if calls>=7 else None)
            with self.assertRaisesRegex(ValueError,"revoked"):
                self.run_signed(p,inputs,provider)
            self.assertTrue(self.opt.state)
            self.assertEqual(self.guard.next_update,0)
            self.assertFalse((p/"complete.json").exists())
            events=[json.loads(x) for x in (p/"updates.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1]["payload"]["reason"],"OPTIMIZER_OUTCOME_UNCERTAIN")
            self.assertTrue((p/"failed.json").exists())

    def test_signed_mutated_validation_denied_before_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=self.signed_inputs(root);p=root/"run"
            self.val[0]["x"][1]=0
            with self.assertRaisesRegex(ValueError,"request scope drift"):
                self.run_signed(p,inputs,self.snapshot)
            self.assertFalse(p.exists())
            self.assertEqual(list(inputs["ledger"].iterdir()),[])

    def test_signed_missing_marker_stops_before_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=self.signed_inputs(root);p=root/"run"
            calls=0
            def provider():
                nonlocal calls
                calls+=1
                if calls==3:
                    next(inputs["ledger"].iterdir()).unlink()
                return self.snapshot()
            with patch.object(SagaTransformer,"forward",side_effect=AssertionError("forward forbidden")):
                with self.assertRaises(FileNotFoundError):
                    self.run_signed(p,inputs,provider)
            self.assertFalse((p/"complete.json").exists())
            self.assertEqual(self.guard.next_update,0)

if __name__=="__main__":
    unittest.main()
