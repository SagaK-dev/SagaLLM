"""Platform measurement negative controls; no training or genuine approval."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sagallm import curriculum_platform_lock as lock


class PlatformLockTests(unittest.TestCase):
    def test_same_size_file_mutation_changes_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"native.so"
            p.write_bytes(b"abc")
            a=lock.file_record(p)
            p.write_bytes(b"def")
            b=lock.file_record(p)
            self.assertEqual(a["size"],b["size"])
            self.assertNotEqual(a["sha256"],b["sha256"])

    def test_probe_pin_and_canonical_encoding(self):
        obj={"schema":lock.SCHEMA,"scope":"OBSERVED_NOT_APPROVED",
             "training_admission":"NOT_AUTHORIZED"}
        raw=lock.canonical(obj)+b"\n"
        with patch("subprocess.check_output",return_value=raw):
            self.assertEqual(lock.verify_fresh(lock.digest(lock.canonical(obj))),obj)
            with self.assertRaisesRegex(ValueError,"measurement drift"):
                lock.verify_fresh("0"*64)
        with patch("subprocess.check_output",return_value=raw+b"\n"):
            with self.assertRaisesRegex(ValueError,"measurement drift"):
                lock.verify_fresh(lock.digest(lock.canonical(obj)))

    def test_missing_runtime_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"Missing runtime file"):
                lock.file_record(Path(tmp)/"absent")

if __name__=="__main__":
    unittest.main()
