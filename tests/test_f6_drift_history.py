"""Negative controls for the historical, read-only comparison."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts import diagnose_f6_drift_history as d


def rows():
    return [{"entry": {"row": i}, "lr": 0.00004, "packed": [{"input": i}],
             "loss": float(i), "clip_norm": 1.0,
             "model_state_sha256": "a" * 64, "optimizer_state_sha256": "b" * 64}
            for i in range(64)]


class DriftHistoryTest(unittest.TestCase):
    def test_same_recorded_fields(self):
        result = d.compare_updates(rows(), rows())
        self.assertEqual(result["matches"], {k: 64 for k in d.FIELDS})
        self.assertIsNone(result["first_observed_difference"])

    def test_optimizer_receipt_difference_with_identical_backward_scalars(self):
        left, right = rows(), rows()
        right[0]["model_state_sha256"] = "c" * 64
        right[0]["optimizer_state_sha256"] = "d" * 64
        result = d.compare_updates(left, right)
        self.assertEqual(result["first_observed_difference"], {"update": 1, "stages": ["optimizer_returned"]})
        self.assertEqual(result["matches"]["loss"], 64)
        self.assertEqual(result["matches"]["model_state_sha256"], 63)

    def test_multiple_stages_at_first_divergence(self):
        left, right = rows(), rows()
        right[2]["loss"] = 99.0
        right[2]["model_state_sha256"] = "c" * 64
        right[3]["packed"] = []
        result = d.compare_updates(left, right)
        self.assertEqual(result["first_observed_difference"], {
            "update": 3, "stages": ["backward_scalar", "optimizer_returned"]})
        self.assertEqual(result["first_difference"]["packed"], 4)
        self.assertEqual(result["max_abs_loss_difference"], 97.0)

    def test_invalid_count_and_fields(self):
        with self.assertRaisesRegex(ValueError, "count"):
            d.compare_updates(rows(), rows()[:-1])
        right = rows()
        del right[0]["loss"]
        with self.assertRaisesRegex(ValueError, "field set"):
            d.compare_updates(rows(), right)

    def test_archive_exact_bytes_and_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "archive.zip"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("known.json", json.dumps({"scope": "synthetic"}))
            data = p.read_bytes()
            spec = {"size": len(data), "sha256": d.f6.digest(data)}
            self.assertEqual(set(d.pinned_zip(p, spec, {"known.json"})), {"known.json"})
            with self.assertRaisesRegex(ValueError, "member set"):
                d.pinned_zip(p, spec, {"unexpected.json"})
            bad = bytearray(data)
            bad[-1] ^= 1
            p.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                d.pinned_zip(p, spec, {"known.json"})

    def test_missing_evidence_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, "exact four"):
            d.audit({})


if __name__ == "__main__":
    unittest.main()
