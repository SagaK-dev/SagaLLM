"""Regression checks for ordered proposals and fail-closed evidence."""
from pathlib import Path
import tempfile
import unittest

from scripts import audit_algorithm_semantic_refinements as audit


class RefinementTests(unittest.TestCase):
    def test_first_eligible(self):
        options = [{"eligible":False}, {"eligible":True,"option":2}, {"eligible":True,"option":3}]
        self.assertEqual(audit.pick(options)["option"], 2)

    def test_no_fallback(self):
        self.assertIsNone(audit.pick([{"eligible":False}]))
        self.assertIsNone(audit.pick([]))

    def test_exact_scope(self):
        self.assertEqual(len(audit.REFINEMENTS),5)
        self.assertEqual(sum(map(len,audit.REFINEMENTS.values())),11)
        for options in audit.REFINEMENTS.values():
            self.assertEqual(len(options),len(set(options)))

    def test_invalid_semantic_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"wrong.zip"
            path.write_bytes(bytes(3921))
            with self.assertRaisesRegex(ValueError,"Semantic ZIP drift"):
                audit.read_semantic(path,{})

    def test_invalid_parent_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"wrong.zip"
            path.write_bytes(b"invalid")
            output = Path(tmp)/"tokenizer.json"
            with self.assertRaisesRegex(ValueError,"Parent archive drift"):
                audit.extract_tokenizer(path,output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
