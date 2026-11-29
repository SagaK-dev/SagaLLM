"""Rights metadata tests; artifact-backed tests run in the dedicated workflow."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from sagallm import java_curriculum_rights as rights
from scripts.audit_curriculum_provenance import read_submission


class BasicTests(unittest.TestCase):
    def test_bad_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"bad.zip"
            p.write_bytes(bytes(4578))
            with self.assertRaisesRegex(ValueError, "ZIP digest drift"):
                rights.read_report(p)

    def test_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"duplicate.json"
            p.write_text('{"decision":"PENDING","decision":"APPROVE"}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                read_submission(p)

    def test_evidence_traversal(self):
        for filename in ("../secret", "/etc/passwd", "a/b", ".", ".."):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                rights.verify_evidence({"filename":filename,"sha256":"0"*64}, ".")

    def test_symlink_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"real.txt").write_bytes(b"synthetic")
            (root/"alias.txt").symlink_to(root/"real.txt")
            with self.assertRaisesRegex(ValueError, "unsafe evidence"):
                rights.verify_evidence({"filename":"alias.txt","sha256":rights.sha(b"synthetic")},root)


@unittest.skipUnless(os.environ.get("SAGA_CURRICULUM_REFINEMENT_ZIP"), "Dedicated pinned-artifact CI")
class PinnedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = rights.read_report(os.environ["SAGA_CURRICULUM_REFINEMENT_ZIP"])
        cls.inv = rights.inventory(cls.report)
        cls.packet = rights.review_template(cls.inv)

    def test_component_coverage(self):
        self.assertEqual(len(self.inv["rows"]),16)
        components = self.inv["components"]
        self.assertEqual(sum(c["kind"]=="task" for c in components),16)
        self.assertEqual(sum(c["kind"]=="source" for c in components),8)
        self.assertTrue(all(len(c["row_ids"]) == (1 if c["kind"]=="task" else 2) for c in components))
        self.assertTrue(all(c["actual_creator"] is None and c["license"] is None and
                            c["rights_status"]=="REVIEW_REQUIRED" for c in components))

    def test_pending_and_gate(self):
        summary = rights.validate_submission(self.inv,self.packet,".")
        self.assertEqual(summary["counts"],{"rights":{"PENDING":24},"semantics":{"PENDING":16}})
        with self.assertRaisesRegex(ValueError,"NOT_AUTHORIZED"):
            rights.require_training_admission(self.inv,self.packet,".")

    def test_report_mutations(self):
        for field,value in (("training_admission","AUTHORIZED"),("candidate_membership_sha256","0"*64),
                            ("rights_review","APPROVED")):
            with self.subTest(field=field):
                report=deepcopy(self.report)
                report[field]=value
                with self.assertRaises(ValueError):
                    rights.inventory(report)
        report=deepcopy(self.report)
        report["rows"][0]["selected"]["task_sha256"]="0"*64
        with self.assertRaises(ValueError):
            rights.inventory(report)

    def test_submission_mutations(self):
        for name,mutation in (
            ("stale inventory",lambda p:p.update(inventory_sha256="0"*64)),
            ("missing",lambda p:p["rights"].pop()),
            ("duplicate",lambda p:p["rights"].__setitem__(0,deepcopy(p["rights"][1]))),
            ("stale semantics",lambda p:p["semantics"][0].update(candidate_row_sha256="0"*64)),
            ("unexpected",lambda p:p["rights"][0].update(authorized=True)),
            ("pending assertion",lambda p:p["rights"][0].update(creator="unverified")),
            ("invalid status",lambda p:p["semantics"][0].update(decision="PASS")),
        ):
            with self.subTest(name=name):
                packet=deepcopy(self.packet)
                mutation(packet)
                with self.assertRaises(ValueError):
                    rights.validate_submission(self.inv,packet,".")

    def test_fabricated_complete_packet_cannot_authorize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            # Synthetic test-only bytes deliberately not a genuine permission.
            raw=b"unit-test fixture; NOT a real attestation"
            (root/"fixture.txt").write_bytes(raw)
            evidence={"filename":"fixture.txt","sha256":rights.sha(raw)}
            packet=deepcopy(self.packet)
            for item in packet["rights"]:
                item.update(decision="APPROVE",creator="synthetic",license_or_permission="synthetic",
                            reviewer="test-only",review_date="2026-11-29",evidence=evidence,
                            scopes={"training":True,"redistribution":False,"modification":True})
            for item in packet["semantics"]:
                item.update(decision="APPROVE",reviewer="test-only",review_date="2026-11-29",
                            rationale="synthetic fixture",evidence=evidence)
            summary=rights.validate_submission(self.inv,packet,root)
            self.assertEqual(summary["counts"],{"rights":{"APPROVE":24},"semantics":{"APPROVE":16}})
            self.assertEqual(summary["reviewer_authority"],"NOT_ESTABLISHED")
            with self.assertRaisesRegex(ValueError,"NOT_AUTHORIZED"):
                rights.require_training_admission(self.inv,packet,root)
            wrong=deepcopy(packet)
            wrong["rights"][0]["scopes"]["training"]=False
            with self.assertRaisesRegex(ValueError,"without training permission"):
                rights.validate_submission(self.inv,wrong,root)
            wrong=deepcopy(packet)
            wrong["rights"][0]["scopes"]["training"]=1
            with self.assertRaisesRegex(ValueError,"Invalid permission scopes"):
                rights.validate_submission(self.inv,wrong,root)
            (root/"fixture.txt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                rights.validate_submission(self.inv,packet,root)

    def test_canonical_training_verifier_rejects_exact_curriculum_injection(self):
        from sagallm.java_diverse_corpus import build_java_diverse_corpus, verify_java_diverse_corpus
        from sagallm.java_algorithm_curriculum import rows, canonical
        from sagallm.java_algorithm_compact_tasks import COMPACT_TASKS
        from sagallm.java_algorithm_clarified_tasks import PROPOSALS
        from sagallm.java_algorithm_refined_tasks import REFINEMENTS
        # Preserve count, family metadata, and a valid recomputed file digest.
        # This tests the canonical gate, not a training run or a generic SFT loader.
        r=next(r for r in rows() if r["id"]=="edit_distance-rolling-ja")
        meta=next(x for x in self.inv["rows"] if x["id"]==r["id"])
        injected=rights.candidate(r,REFINEMENTS[r["id"]][meta["selected_option"]-1])
        self.assertEqual(rights.sha(canonical(injected)),meta["candidate_row_sha256"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"canonical"
            build_java_diverse_corpus(root)
            self.assertEqual(verify_java_diverse_corpus(root)["status"],"PASS")
            path=root/"train.jsonl"
            lines=path.read_bytes().splitlines()
            lines[0]=canonical(injected)
            raw=b"\n".join(lines)+b"\n"
            path.write_bytes(raw)
            mf=root/"manifest.json"
            manifest=json.loads(mf.read_bytes())
            manifest["files"]["train"]["sha256"]=hashlib.sha256(raw).hexdigest()
            mf.write_text(json.dumps(manifest,ensure_ascii=False))
            with self.assertRaisesRegex(ValueError,"Noncanonical generated Java source"):
                verify_java_diverse_corpus(root)


if __name__=="__main__":
    unittest.main()
