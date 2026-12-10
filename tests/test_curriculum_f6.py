"""Standard-library negative paths; archived replay itself runs in hosted CI."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import audit_curriculum_f6 as audit


class F6Tests(unittest.TestCase):
    def test_contract_pin_excludes_only_self_hash(self):
        c={"seed":17,"arm":"synthetic"}
        pin=audit.contract_pin(c)
        c["contract_sha256"]=pin
        self.assertEqual(audit.contract_pin(c),pin)
        c["seed"]=29
        self.assertNotEqual(audit.contract_pin(c),pin)

    def test_report_serialization_and_nonfinite(self):
        self.assertEqual(audit.obj(audit.serialized({"scope":"synthetic"})),
                         {"scope":"synthetic"})
        with self.assertRaisesRegex(ValueError,"serialization"):
            audit.obj(b'{"scope":"synthetic"}')
        with self.assertRaises(ValueError):
            audit.canonical({"loss":float("nan")})

    def test_fresh_comparison_detects_changed_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            names=["synthetic-rehearsal.json","synthetic-traces/17-a.jsonl"]
            pins={n:audit.digest(b"fixture") for n in names}
            for n in names:
                path=root/n
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"fixture")
            with patch.object(audit,"MEMBERS",pins):
                self.assertEqual(audit.compare_fresh({},root)["status"],"EXACT_MATCH")
                (root/names[1]).write_bytes(b"changed")
                result=audit.compare_fresh({},root)
                self.assertEqual(result["status"],"DRIFT_DETECTED")
                self.assertFalse(result["members"][names[1]])
                (root/names[1]).unlink()
                with self.assertRaisesRegex(ValueError,"Missing or unsafe"):
                    audit.compare_fresh({},root)

    def test_deny_before_archive_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"output.json"
            argv=["f6","--archive","absent","--contracts","absent",
                  "--output",str(target),"--require-executable"]
            with patch("sys.argv",argv),patch.object(audit,"archive",
                    side_effect=AssertionError("archive accessed")):
                with self.assertRaisesRegex(SystemExit,"training not authorized"):
                    audit.main()
            self.assertFalse(target.exists())

    def test_sha_and_loss_bounds(self):
        self.assertTrue(audit.is_sha("a"*64))
        self.assertFalse(audit.is_sha("A"*64))
        self.assertFalse(audit.finite(float("inf")))
        self.assertFalse(audit.finite(-1.0))
        self.assertFalse(audit.finite(True))
        self.assertTrue(audit.finite(0.0))


if __name__=="__main__":
    unittest.main()
