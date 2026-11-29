"""Pure schedule tests plus pinned-archive integration in dedicated CI."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest

from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_training_readiness as readiness
from sagallm import java_curriculum_rights as rights


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.rows = [format(i, "064x") for i in range(16)]

    def test_matched_budget(self):
        for seed in pilot.SEEDS:
            p = pilot.slot_plan(self.rows, seed)
            self.assertEqual(p["planned_updates_per_arm"], 64)
            self.assertEqual(p["planned_slots_per_arm"], 256)
            self.assertEqual(p["shared_canonical_slots"], 240)
            self.assertEqual(p["treatment_candidate_slots"], 16)
            self.assertEqual(p["control_only_canonical_slots"], 16)
            self.assertEqual(len(set(p["replacement_positions"])), 16)
            self.assertEqual(len({i//4 for i in p["replacement_positions"]}), 16)
            self.assertTrue(all(0 <= i < 256 for i in p["replacement_positions"]))
            self.assertNotEqual(p["control_abstract_schedule_sha256"],
                                p["treatment_abstract_schedule_sha256"])

    def test_deterministic_order(self):
        for seed in pilot.SEEDS:
            self.assertEqual(pilot.slot_plan(self.rows, seed),
                             pilot.slot_plan(list(reversed(self.rows)), seed))

    def test_seed_effect(self):
        plans = [pilot.slot_plan(self.rows, seed) for seed in pilot.SEEDS]
        self.assertEqual(len({p["candidate_order_sha256"] for p in plans}), 3)
        self.assertEqual(len({p["treatment_abstract_schedule_sha256"] for p in plans}), 3)
        self.assertEqual(len({p["control_abstract_schedule_sha256"] for p in plans}), 1)

    def test_reject_unknown_seed(self):
        for seed in (0, 17.0, True, "17"):
            with self.assertRaises(ValueError):
                pilot.slot_plan(self.rows, seed)

    def test_reject_missing_duplicate_invalid_digests(self):
        for rows in (self.rows[:-1], self.rows[:-1]+self.rows[:1],
                     self.rows[:-1]+["x"*64]):
            with self.assertRaises(ValueError):
                pilot.slot_plan(rows, 17)

    def test_reject_forged_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"forged.zip"
            path.write_bytes(bytes(pilot.ZIP_SIZE))
            with self.assertRaisesRegex(ValueError, "digest drift"):
                pilot.verify_previous(path, {})


@unittest.skipUnless(os.environ.get("SAGA_CURRICULUM_PILOT_DIR"),
                     "Dedicated pinned-artifact CI")
class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["SAGA_CURRICULUM_PILOT_DIR"])
        cls.path = root/"readiness.zip"
        cls.replay = readiness.build(root/"refinement.zip", root/"provenance.zip",
                                     root/"reference.zip", root/"boundary.zip", Path.cwd())
        cls.previous = pilot.verify_previous(cls.path, cls.replay)
        cls.inv = rights.inventory(rights.read_report(root/"refinement.zip"))

    def test_complete_design_stays_blocked(self):
        p = pilot.build_plan(self.previous, self.inv)
        self.assertEqual(p["status"], "DRAFT_BLOCKED_NOT_EXECUTABLE")
        self.assertEqual(p["training_admission"], "NOT_AUTHORIZED")
        self.assertEqual(len(p["inherited_blockers"]), 6)
        self.assertEqual(len(p["unfrozen_inputs"]), 9)
        self.assertTrue(all(v is None for v in p["unfrozen_inputs"].values()))
        self.assertEqual(p["actual_exposure"], "NOT_RUN")
        self.assertFalse(p["weights_loaded"])
        self.assertFalse(p["heldout_scoring"])
        self.assertEqual(p["design"]["supervised_token_budget"], "NOT_MATCHED_OR_MEASURED")
        self.assertEqual(p, pilot.build_plan(self.previous, self.inv))

    def test_reject_readiness_replay_mutation(self):
        changed = deepcopy(self.replay)
        changed["pending_rights"] = 0
        with self.assertRaisesRegex(ValueError, "replay differs"):
            pilot.verify_previous(self.path, changed)

    def test_reject_admission_escalation(self):
        changed = deepcopy(self.previous)
        changed["training_admission"] = "AUTHORIZED"
        with self.assertRaisesRegex(ValueError, "scope drift"):
            pilot.build_plan(changed, self.inv)

    def test_reject_candidate_membership_drift(self):
        changed = deepcopy(self.inv)
        changed["rows"][0]["candidate_row_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "membership drift"):
            pilot.build_plan(self.previous, changed)


if __name__ == "__main__":
    unittest.main()
