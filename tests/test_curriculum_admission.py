"""Aggregate admission remains deny-only even with valid synthetic decisions."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import audit_curriculum_admission as audit
from scripts import audit_curriculum_execution_contract as f1
from scripts import audit_curriculum_runtime as f2
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_v018_training as historical
from sagallm import java_curriculum_rights as rights
from sagallm.curriculum_runtime import contract_digest
from sagallm.curriculum_update_trace import plan_pin


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.inv={"membership_sha256":rights.MEMBERSHIP,"rows":[{}]*16,"components":[{}]*24}
        scope={"training_admission":"NOT_AUTHORIZED","training_performed":False,
               "independent_evaluation":"NOT_RUN","issue_22":"OPEN_NOT_RESOLVED"}
        self.ready={**scope,"schema":"sagallm-curriculum-pretraining-readiness-v1",
            "status":"BLOCKED_REVIEW_AND_AUTHORIZATION_REQUIRED",
            "membership_sha256":rights.MEMBERSHIP,"candidate_rows":16,"pending_rights":24,
            "pending_semantic":16,"technical_fit":"PASS_PINNED_METADATA",
            "rights_review":"REVIEW_REQUIRED","semantic_review":"REVIEW_REQUIRED",
            "reviewer_authority":"NOT_ESTABLISHED","weights_loaded":False}
        plan=[{"row_sha256":[f"{i+1:064x}"],"encoded_group_sha256":"a"*64,
               "supervised_tokens":2,"sequence_positions":3,"microbatch_size":4,
               "padded_positions":3} for i in range(64)]
        contracts=[]
        records=[]
        for seed in pilot.SEEDS:
            for arm in f1.ARMS:
                c={"seed":seed,"arm":arm,"trace_plan":deepcopy(plan),
                    "trace_plan_sha256":plan_pin(plan),"per_update_lr":[0.00004]*64,
                    "parent_checkpoint_sha256":historical.BEST,
                    "tokenizer_sha256":historical.TOKENIZER,"data_manifest_sha256":historical.DATA,
                    "optimizer":deepcopy(f1.OPTIMIZER),"lr_schedule":deepcopy(f1.LR),
                    "optimizer_spec_status":"PROPOSED_NOT_APPROVED",
                    "tokenizer_runtime_version":"fixture","training_admission":"NOT_AUTHORIZED"}
                c["contract_sha256"]=contract_digest(c)
                contracts.append(c)
                records.append({"seed":seed,"arm":arm,"contract_sha256":c["contract_sha256"],
                    "trace_plan_sha256":c["trace_plan_sha256"],"planned_updates":64,
                    "historical_initial_tensor_digest":"NOT_ESTABLISHED","actual_runtime_binding":"NOT_RUN"})
        self.contract={**scope,"schema":"sagallm-curriculum-execution-contract-v1",
            "status":"PROSPECTIVE_CONTRACTS_BLOCKED","membership_sha256":rights.MEMBERSHIP,
            "environment_lock":"NOT_ESTABLISHED","validation_protocol":"NOT_FROZEN",
            "test_protocol":"NOT_FROZEN","trusted_review_authorization":"NOT_ESTABLISHED",
            "compute_matched":"NOT_ESTABLISHED","weights_loaded":False,
            "test_tokenization_or_scoring":False,"model_selection_permitted":False,"contracts":contracts}
        self.runtime={**scope,"schema":"sagallm-curriculum-runtime-audit-v1",
            "status":"PINNED_CONTRACTS_VERIFIED_RUNTIME_ADMISSION_BLOCKED",
            "source":{"run_id":f2.RUN,"artifact_id":f2.ARTIFACT,"zip_sha256":f2.ZIP_SHA,
                      "report_sha256":f2.REPORT_SHA},
            "environment_lock":"NOT_ESTABLISHED","historical_checkpoint_loaded":False,
            "observed_environment":{"tokenizers":"fixture"},"contracts":records}

    def verify(self):
        return audit.verify_technical(self.contract,self.runtime,self.ready,self.inv)

    def test_technical_recount_only(self):
        result=self.verify()
        self.assertEqual(result["contract_count"],9)
        self.assertEqual(result["planned_updates"],576)
        self.assertEqual(result["actual_optimizer_exposure"],"NOT_RUN")

    def test_cross_binding_and_rehashed_contract_drift(self):
        self.runtime["contracts"][0]["contract_sha256"]="b"*64
        with self.assertRaisesRegex(ValueError,"cross-binding"):
            self.verify()
        self.runtime["contracts"][0]["contract_sha256"]=self.contract["contracts"][0]["contract_sha256"]
        self.contract["contracts"][0]["per_update_lr"][0]=0.001
        self.contract["contracts"][0]["contract_sha256"]=contract_digest(self.contract["contracts"][0])
        with self.assertRaisesRegex(ValueError,"settings drift"):
            self.verify()

    def test_scope_escalation_and_membership_drift(self):
        self.runtime["training_performed"]=True
        with self.assertRaisesRegex(ValueError,"scope escalation"):
            self.verify()
        self.runtime["training_performed"]=False
        self.inv["membership_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"inventory scope"):
            self.verify()

    def test_signed_decisions_never_unlock(self):
        for review in (None,{"status":"SIGNATURES_VALID_UNDER_SUPPLIED_PINNED_POLICY"}):
            gates=audit.gate_rows(review)
            self.assertEqual(sum(g["blocking"] for g in gates),12)
            self.assertEqual(gates[-1]["status"],"NOT_AUTHORIZED")
            self.assertTrue(gates[-1]["blocking"])
            with self.assertRaisesRegex(ValueError,"training not authorized"):
                audit.require_training_admission()

    def test_archive_pin_and_member_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"fixture.zip"
            data=pilot.serialized({"fixture":True})
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("report.json",data)
            raw=p.read_bytes()
            pin=(1,2,len(raw),rights.sha(raw),"report.json",rights.sha(data))
            self.assertEqual(audit.pinned_report(p,pin),{"fixture":True})
            with self.assertRaisesRegex(ValueError,"report digest"):
                audit.pinned_report(p,(*pin[:-1],"0"*64))
            changed=bytearray(raw)
            changed[0]^=1
            p.write_bytes(changed)
            with self.assertRaisesRegex(ValueError,"archive digest"):
                audit.pinned_report(p,pin)

    def test_private_review_is_redacted_and_no_authority(self):
        fake={"status":"SIGNATURES_VALID_UNDER_SUPPLIED_PINNED_POLICY",
              "membership_sha256":rights.MEMBERSHIP,"rights_decisions":24,
              "semantic_decisions":16,"training_admission":"NOT_AUTHORIZED",
              "policy_sha256":"a"*64,"packet_sha256":"b"*64,"verified_signatures":2,
              "reviewer":"private-person"}
        with patch.object(audit.signatures,"read_json",return_value={}), \
             patch.object(audit.signatures,"verify_packet",return_value=fake) as verify:
            result=audit.private_review(self.inv,packet="p",evidence_dir="e",policy="k",
                expected_policy_sha256="a"*64,envelope="s",as_of="2026-12-06")
        verify.assert_called_once()
        self.assertNotIn("private-person",str(result))
        self.assertEqual(result["human_identity_and_legal_authority"],"NOT_ESTABLISHED")
        self.assertTrue(all(g["blocking"] for g in audit.gate_rows(result)[1:]))

    def test_partial_private_inputs_rejected(self):
        args=SimpleNamespace(refinement="r",provenance="p",readiness="a",contract="c",
                             runtime="t",packet="private")
        with patch.object(rights,"read_report"),patch.object(rights,"inventory",return_value=self.inv), \
             patch.object(audit.readiness,"read_archive"),patch.object(audit.readiness,"verify_provenance"), \
             patch.object(audit,"pinned_report"),patch.object(f2,"read_f1"), \
             patch.object(audit,"verify_technical"):
            with self.assertRaisesRegex(ValueError,"Incomplete private"):
                audit.build(args)


if __name__=="__main__":
    unittest.main()
