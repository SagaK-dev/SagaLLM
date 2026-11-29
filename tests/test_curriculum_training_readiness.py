"""Regression coverage for cumulative curriculum pretraining readiness."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest

from scripts import audit_curriculum_training_readiness as audit
from sagallm import java_curriculum_rights as rights


class BasicTests(unittest.TestCase):
    def test_history_has_exact_transition_observations(self):
        self.assertEqual(len(audit.HISTORY),5)
        self.assertEqual(sum(r[3] is None for r in audit.HISTORY),4)
        self.assertEqual(audit.HISTORY[-1][4],rights.SNAPSHOT)

    def test_reject_wrong_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"wrong.zip"
            p.write_bytes(bytes(audit.PROVENANCE[1]))
            with self.assertRaisesRegex(ValueError,"Archive pin mismatch"):
                audit.read_archive(p,audit.PROVENANCE)


@unittest.skipUnless(os.environ.get("SAGA_CURRICULUM_READINESS_DIR"),"Dedicated pinned-artifact CI")
class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(os.environ["SAGA_CURRICULUM_READINESS_DIR"])
        cls.root=root
        cls.inv=rights.inventory(rights.read_report(root/"refinement.zip"))
        cls.bundle=audit.read_archive(root/"provenance.zip",audit.PROVENANCE)
        cls.ref=audit.read_archive(root/"reference.zip",audit.REFERENCE)["algorithm-curriculum-report.json"]
        cls.boundary=audit.read_archive(root/"boundary.zip",audit.BOUNDARY)["compact-contract-boundaries.json"]

    def test_reconcile_complete_evidence(self):
        summary=audit.verify_provenance(self.bundle,self.inv)
        self.assertEqual(summary["counts"],{"rights":{"PENDING":24},"semantics":{"PENDING":16}})
        report=audit.verify_references(self.ref,self.boundary,self.inv)
        self.assertEqual(report["historical_development_comparisons"],96)
        self.assertEqual(report["historical_boundary_comparisons"],80)
        self.assertFalse(report["fresh_java_execution"])

    def test_readiness_remains_blocked(self):
        report=audit.build(self.root/"refinement.zip",self.root/"provenance.zip",
            self.root/"reference.zip",self.root/"boundary.zip",Path.cwd())
        self.assertEqual(report["status"],"BLOCKED_REVIEW_AND_AUTHORIZATION_REQUIRED")
        self.assertEqual(report["training_admission"],"NOT_AUTHORIZED")
        self.assertEqual(len(report["history_observations"]),5)
        self.assertEqual(len(report["blockers"]),6)
        self.assertFalse(report["training_performed"])

    def test_reject_rights_scope_escalation(self):
        bundle=deepcopy(self.bundle)
        bundle["training-readiness.json"]["training_admission"]="AUTHORIZED"
        with self.assertRaisesRegex(ValueError,"Rights readiness drift"):
            audit.verify_provenance(bundle,self.inv)

    def test_reject_approval_mutation(self):
        bundle=deepcopy(self.bundle)
        bundle["review-submission-template.json"]["rights"][0]["decision"]="APPROVE"
        with self.assertRaisesRegex(ValueError,"Pending review template drift"):
            audit.verify_provenance(bundle,self.inv)

    def test_reject_changed_reference_result(self):
        ref=deepcopy(self.ref)
        ref["reference_results"][0]["checks"][0]["actual_stdout_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"Historical oracle mismatch"):
            audit.verify_references(ref,self.boundary,self.inv)

    def test_reject_changed_boundary_source(self):
        boundary=deepcopy(self.boundary)
        boundary["results"][0]["source_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"Boundary implementation drift"):
            audit.verify_references(self.ref,boundary,self.inv)

    def test_reject_duplicate_boundary_case(self):
        boundary=deepcopy(self.boundary)
        cases=boundary["results"][0]["checks"]
        cases[1]=deepcopy(cases[0])
        with self.assertRaisesRegex(ValueError,"Boundary case count drift"):
            audit.verify_references(self.ref,boundary,self.inv)


if __name__=="__main__":
    unittest.main()
