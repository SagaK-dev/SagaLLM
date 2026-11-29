"""Ensure decisions stay attached to the exact Japanese proposal."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest

from sagallm import java_curriculum_rights as rights
from scripts.floyd_review_inventory import proposal_inventory, ROOT

ARCHIVE = os.environ.get("SAGA_CURRICULUM_REFINEMENT_ZIP")
TARGET = "unweighted_graph_distance-floyd-ja"


@unittest.skipUnless(ARCHIVE, "Dedicated pinned-artifact CI")
class FloydPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = rights.inventory(rights.read_report(ARCHIVE))
        cls.proposal = proposal_inventory(cls.baseline)
        cls.packet = rights.review_template(cls.proposal)

    def test_only_the_target_and_its_task_component_change(self):
        before, after = self.baseline, self.proposal
        self.assertEqual(len(after["rows"]), 16)
        self.assertEqual(len(after["components"]), 24)
        self.assertEqual([b["id"] for a, b in zip(before["rows"], after["rows"]) if a != b], [TARGET])
        old = {c["id"]: c for c in before["components"]}
        new = {c["id"]: c for c in after["components"]}
        self.assertEqual(sum(old[k] == new[k] for k in old.keys() & new.keys()), 23)
        for items, diff in ((old, old.keys() - new.keys()), (new, new.keys() - old.keys())):
            key, = diff
            self.assertEqual((items[key]["kind"], items[key]["row_ids"]), ("task", [TARGET]))
        self.assertEqual(self.packet["inventory_sha256"],
                         "25ea4d7e2d5db44a6cf4f4d8a4d5b213127833abf68f0756211cabe98042a75a")

    def test_old_and_new_packets_reject_each_other(self):
        for source, destination in ((self.baseline, self.proposal), (self.proposal, self.baseline)):
            with self.assertRaisesRegex(ValueError, "identity drift"):
                rights.validate_submission(destination, rights.review_template(source), ".")

    def test_old_row_rejected_under_new_packet_identity(self):
        packet = deepcopy(self.packet)
        old = next(r for r in self.baseline["rows"] if r["id"] == TARGET)
        next(r for r in packet["semantics"] if r["row_id"] == TARGET)["candidate_row_sha256"] = old["candidate_row_sha256"]
        with self.assertRaisesRegex(ValueError, "Stale review"):
            rights.validate_submission(self.proposal, packet, ".")

    def test_private_single_decision_and_missing_evidence(self):
        packet = deepcopy(self.packet)
        entry = next(r for r in packet["semantics"] if r["row_id"] == TARGET)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            path.write_bytes(b"synthetic rejection fixture")
            entry.update(decision="REJECT", reviewer="test-reviewer", review_date="2026-11-29",
                         rationale="Synthetic fixture", evidence={"filename": path.name, "sha256": rights.sha(path.read_bytes())})
            result = rights.validate_submission(self.proposal, packet, tmp)
            self.assertEqual(result["counts"], {"rights": {"PENDING": 24}, "semantics": {"PENDING": 15, "REJECT": 1}})
            self.assertEqual(result["training_admission"], "NOT_AUTHORIZED")
            with self.assertRaisesRegex(ValueError, "NOT_AUTHORIZED"):
                rights.require_training_admission(self.proposal, packet, tmp)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "evidence file"):
                rights.validate_submission(self.proposal, packet, tmp)

    def test_worksheet_quotes_bound_prompts_and_oracle_examples(self):
        sheet = (ROOT / "docs/FLOYD_JA_BILINGUAL_REVIEW.md").read_text(encoding="utf-8")
        prompts = [block.split("\n```", 1)[0] for block in sheet.split("```text\n")[1:]]
        by_id = {r["id"]: r for r in self.proposal["rows"]}
        self.assertEqual([rights.sha(t.encode()) for t in prompts],
                         [by_id[f"unweighted_graph_distance-floyd-{lang}"]["selected_task_sha256"] for lang in ("ja", "en")])
        for i, (stdin, expected) in enumerate((("3 2 0 1 1 2 2 0", "2"), ("3 1 0 1 2 0", "-1"), ("1 0 0 0", "0")), 1):
            self.assertIn(f"| `{stdin}` | |", sheet)
            self.assertIn(f"| {i} | {expected.replace('-', '−')} |", sheet)
            self.assertEqual(rights.original.oracle("unweighted_graph_distance", stdin), expected + "\n")
