"""Synthetic and negative-path tests only; no real curriculum optimization."""
from io import BytesIO
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch
import zipfile

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_runtime import model_snapshot
from sagallm.curriculum_production_adapter import (run_production_curriculum,
    TrainingNotAuthorized, production_status)
from scripts import audit_curriculum_final_preflight as f4
from scripts import audit_curriculum_wheel_lock as wheels
from scripts import prepare_curriculum_private_review as review
from sagallm import java_curriculum_rights as rights


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.cfg=ModelConfig(vocab_size=32,hidden_size=16,num_layers=1,num_heads=2,
            num_kv_heads=1,intermediate_size=32,max_position_embeddings=16)
        self.model=SagaTransformer(self.cfg)
        self.state={"config":self.cfg.to_dict(),"model":self.model.state_dict(),
                    "step":0,"train_state":{"tokenizer_sha256":"a"*64}}
        self.expected=model_snapshot(self.model)

    def inspect(self, state=None, pin=None):
        buf=BytesIO()
        torch.save(self.state if state is None else state,buf)
        raw=buf.getvalue()
        return f4.inspect_checkpoint(raw,expected_sha256=rights.sha(raw) if pin is None else pin,
            expected_parameters=self.cfg.parameter_count(),context=16,tokenizer_vocab=32,
            tokenizer_sha256="a"*64)

    def test_exact_cpu_checkpoint_snapshot_without_forward(self):
        rng=torch.get_rng_state().clone()
        with patch.object(SagaTransformer,"forward",side_effect=AssertionError("forward forbidden")):
            report=self.inspect()
        self.assertEqual(report["state_sha256"],self.expected["state_sha256"])
        self.assertEqual(report["topology_sha256"],self.expected["topology_sha256"])
        self.assertFalse(report["optimizer_restored"])
        self.assertFalse(report["training_performed"])
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_bad_pin_denied_before_loader(self):
        with patch.object(torch,"load",side_effect=AssertionError("loader forbidden")):
            with self.assertRaisesRegex(ValueError,"byte pin drift"):
                self.inspect(pin="0"*64)

    def test_bad_tied_weight_rejected(self):
        self.state["model"]["lm_head.weight"]=self.state["model"]["lm_head.weight"].clone()
        self.state["model"]["lm_head.weight"][0,0]+=1
        with self.assertRaisesRegex(ValueError,"tied weight drift"):
            self.inspect()

    def test_nonfinite_and_shape_drift(self):
        key="norm.weight"
        old=self.state["model"][key]
        self.state["model"][key]=torch.full_like(old,float("nan"))
        with self.assertRaisesRegex(ValueError,"tensor layout/value"):
            self.inspect()
        self.state["model"][key]=old[:-1]
        with self.assertRaisesRegex(ValueError,"tensor layout/value"):
            self.inspect()

    def test_production_boundary_no_access(self):
        class Trap:
            def __fspath__(self):
                raise AssertionError("path accessed")
        with self.assertRaises(TrainingNotAuthorized):
            run_production_curriculum(contract_path=Trap(),checkpoint_path=Trap(),
                dataset_path=Trap(),profile_path=Trap(),grant_path=Trap(),output_path=Trap())
        self.assertEqual(production_status()["optimizer_updates"],0)

    def test_private_review_files_are_exclusive_and_pending(self):
        materials={"packet":{"rights":[{"decision":"PENDING"}]*24,
                              "semantics":[{"decision":"PENDING"}]*16},
                   "semantic_worksheets":[{"decision":"PENDING"}]*16,
                   "rights_components":[{}]*24}
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"private"
            with patch.object(review.rights,"read_report"), \
                 patch.object(review.rights,"inventory"), \
                 patch.object(review,"review_materials",return_value=materials):
                result=review.prepare("fixture",output)
                self.assertEqual(result["training_admission"],"NOT_AUTHORIZED")
                self.assertEqual(result["rights_pending"],24)
                self.assertEqual(result["semantics_pending"],16)
                with self.assertRaises(FileExistsError):
                    review.prepare("fixture",output)
            packet=json.loads((output/"review-submission.json").read_bytes())
            self.assertTrue(all(r["decision"]=="PENDING" for r in packet["rights"]+packet["semantics"]))
            self.assertEqual((output/"review-submission.json").stat().st_mode & 0o777,0o600)
            self.assertEqual((output/"evidence").stat().st_mode & 0o777,0o700)

    def test_wheel_lock_metadata_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"sample-1.0-py3-none-any.whl"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("sample-1.0.dist-info/METADATA","Name: Sample\nVersion: 1.0\n")
                z.writestr("sample/_vendor/dependency-2.0.dist-info/METADATA",
                           "Name: Dependency\nVersion: 2.0\n")
            entries=wheels.inventory(Path(tmp))
            self.assertEqual(entries[0]["name"],"sample")
            self.assertIn(entries[0]["sha256"],wheels.lock_text(entries))
            old=entries[0]["sha256"]
            with zipfile.ZipFile(p,"a") as z:z.writestr("other.py","changed")
            self.assertNotEqual(wheels.inventory(Path(tmp))[0]["sha256"],old)
            (Path(tmp)/"unexpected.txt").write_text("x")
            with self.assertRaisesRegex(ValueError,"Unexpected wheelhouse"):
                wheels.inventory(Path(tmp))

    def test_wheel_root_metadata_conflict_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"sample-1.0-py3-none-any.whl"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("sample-1.0.dist-info/METADATA","Name: Sample\nVersion: 1.0\n")
                z.writestr("other-1.0.dist-info/METADATA","Name: Other\nVersion: 1.0\n")
            with self.assertRaisesRegex(ValueError,"Invalid root wheel metadata"):
                wheels.inventory(Path(tmp))
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("sample-1.0.dist-info/METADATA","Name: Other\nVersion: 1.0\n")
            with self.assertRaisesRegex(ValueError,"filename/metadata drift"):
                wheels.inventory(Path(tmp))


if __name__=="__main__":
    unittest.main()
