"""Metadata and train-only prospective schedule checks."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import audit_curriculum_pilot_inputs as audit
from scripts import audit_curriculum_pilot_design as pilot


class UnitTests(unittest.TestCase):
    def test_totals_include_padding_and_response_tokens(self):
        items=[{"positions":10+i%4,"supervised":3,"family":"f"+str(i%2)}
               for i in range(256)]
        self.assertEqual(audit.totals(items),{"slots":256,"supervised_tokens":768,
            "sequence_positions":2944,"padded_positions":3328,"family_count":2})

    def test_incomplete_slots_rejected(self):
        with self.assertRaisesRegex(ValueError,"Slot count"):
            audit.totals([])

    def test_wrong_parent_size_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.zip"
            p.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"size/path drift"):
                audit.parent_inputs(p,Path(tmp))

    def test_forged_pilot_archive_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.zip"
            p.write_bytes(bytes(audit.PILOT_SIZE))
            with self.assertRaisesRegex(ValueError,"Archive pin mismatch"):
                audit.verify_pilot(p,{})

    def test_matched_mapping_and_delta(self):
        rows=[{"family":"a"+str(i%90),"id":str(i)} for i in range(300)]
        candidates={audit.row_hash(r):r for r in
                    [{"family":"new"+str(i%4),"id":"new"+str(i)} for i in range(16)]}
        def measure(row, tok):
            return {"row_sha256":audit.row_hash(row),"family":row["family"],
                    "positions":20,"supervised":10 if row["id"].startswith("new") else 5}
        plan=pilot.slot_plan(list(candidates),17)
        with patch.object(audit,"measure",side_effect=measure):
            result=audit.measured_schedule(rows,candidates,17,plan,None)
            self.assertEqual(result["shared_canonical_slots"],240)
            self.assertEqual(result["delta_treatment_minus_control"]["supervised_tokens"],80)
            self.assertEqual(result["delta_treatment_minus_control"]["slots"],0)
            self.assertEqual(result["actual_optimizer_exposure"],"NOT_RUN")
            self.assertEqual(result,audit.measured_schedule(rows,candidates,17,plan,None))
            changed=deepcopy(plan)
            changed["candidate_order_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"Abstract order drift"):
                audit.measured_schedule(rows,candidates,17,changed,None)

    def test_candidate_order_and_abstract_positions_reject_mutation(self):
        rows=[{"family":"a","id":str(i)} for i in range(256)]
        candidates={audit.row_hash(r):r for r in
                    [{"family":"new","id":"new"+str(i)} for i in range(16)]}
        plan=pilot.slot_plan(list(candidates),17)
        plan["replacement_positions"][0]=plan["replacement_positions"][1]
        def measure(row, tok):
            return {"row_sha256":audit.row_hash(row),"family":row["family"],
                    "positions":20,"supervised":5}
        with patch.object(audit,"measure",side_effect=measure):
            with self.assertRaisesRegex(ValueError,"Replacement positions"):
                audit.measured_schedule(rows,candidates,17,plan,None)


@unittest.skipUnless(os.environ.get("SAGA_PILOT_INPUT_DIR"),"Dedicated archive CI")
class EvidenceTests(unittest.TestCase):
    def test_actual_archive_and_train_schedule(self):
        root=Path(os.environ["SAGA_PILOT_INPUT_DIR"])
        args=SimpleNamespace(**{k:root/(k+".zip") for k in
            ("refinement","provenance","reference","boundary","readiness","pilot","parent")},
            repo=Path.cwd())
        report=audit.build(args)
        self.assertEqual(report["training_admission"],"NOT_AUTHORIZED")
        self.assertEqual(report["proposed_parent"]["checkpoint_sha256"],audit.historical.BEST)
        self.assertEqual(report["canonical_splits"]["train"]["count"],17080)
        self.assertEqual(report["canonical_splits"]["validation"]["count"],228)
        self.assertEqual(report["canonical_splits"]["test"]["count"],228)
        self.assertFalse(report["test_tokenization_or_scoring"])
        self.assertFalse(report["weights_loaded"])
        self.assertFalse(report["training_performed"])
        self.assertEqual(len(report["prospective_schedules"]),3)
        for plan in report["prospective_schedules"]:
            self.assertEqual(plan["shared_canonical_slots"],240)
            self.assertEqual(plan["control"]["slots"],256)
            self.assertEqual(plan["treatment"]["slots"],256)
            self.assertGreater(plan["treatment"]["supervised_tokens"],0)
            self.assertEqual(plan["actual_optimizer_exposure"],"NOT_RUN")


if __name__=="__main__":
    unittest.main()
