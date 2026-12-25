"""Synthetic verifier controls; no model allocation or archived data required."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts import audit_adamw_shape_cross_vendor as a


def h(value):
    return a.digest(str(value).encode())


def fixture(vendor):
    cpu = {"vendor_id": vendor, "cpu family": "6", "model": "1", "model name": vendor,
           "stepping": "0", "flags": "avx2"}
    report = {"schema": "synthetic-adamw-shape-v1", "scope": "SYNTHETIC_ONLY",
              "training_admission": "NOT_AUTHORIZED", "real_training": False,
              "independent_benchmark": "NOT_RUN", "cross_host_parity": "NOT_ESTABLISHED",
              "hardware": {"architecture": "x86_64", "cpu_capability": "AVX2", "cpu": cpu,
                           "torch_build": "fixture", "torch_parallel": "fixture"},
              "runtime": a.RUNTIME, "MKL_CBWR": "COMPATIBLE", "parameter_count": 1722048,
              "config": a.CONFIG, "steps": 32, "split": 17, "seeds": list(a.SEEDS),
              "pool": 8, "batch": 4, "length": 64, "results": {},
              "wide_direct_exact": True, "timing": "NOT_RUN"}
    files = {}
    for name in a.NAMES:
        rows = [{"step": i, "group": (i - 1) % 8, "loss": float(i),
                 "gradient": h(f"g{i}"), "weights": h(f"w{i}"), "moments": h(f"m{i}")}
                for i in range(1, 33)]
        raw = b"".join(a.canonical(row) + b"\n" for row in rows)
        files[name + ".jsonl"] = raw
        boundary = {k: rows[16][k] for k in ("weights", "moments")} | {"rng": h("boundary")}
        final = {k: rows[-1][k] for k in ("weights", "moments")} | {"rng": h("final")}
        report["results"][name] = {"continuous_sha256": a.digest(raw), "resumed_sha256": a.digest(raw),
                                   "boundary": boundary, "restored": boundary, "final": final}
    files["shape-resume.json"] = a.canonical(report)
    return files


def provenance():
    intel = a.parse(fixture("GenuineIntel")["shape-resume.json"])
    cpu = intel["hardware"]["cpu"]
    identity = a.canonical({"schema": "sagallm-intel-probe-v1", "scope": "SYNTHETIC_ONLY",
                            "training_admission": "NOT_AUTHORIZED", "status": "ELIGIBLE",
                            "platform": "Linux", "architecture": "x86_64", "homogeneous": True,
                            "logical_cpus": 4, "cpu": {k: cpu[k] for k in a.CPU_KEYS} | {"avx2": True}})
    receipt = a.canonical({"schema": "sagallm-shape-wheel-evidence-v1", "scope": "SYNTHETIC_ONLY",
                           "training_admission": "NOT_AUTHORIZED", "archive_id": a.F4_ARTIFACT,
                           "archive_sha256": a.F4_ZIP_SHA, "lock_sha256": a.MEMBERS["requirements.lock"],
                           "manifest_sha256": a.MEMBERS["wheels.json"],
                           "identity_sha256": a.digest(identity),
                           "verified_distributions": {"locked_distributions": 30, "bootstrap_exceptions": {}}})
    return identity, receipt


def alter_trace(files, name, field):
    rows = [a.parse(line) for line in files[name + ".jsonl"].splitlines()]
    rows[3][field] = h("altered")
    raw = b"".join(a.canonical(row) + b"\n" for row in rows)
    files[name + ".jsonl"] = raw
    r = a.parse(files["shape-resume.json"])
    r["results"][name]["continuous_sha256"] = r["results"][name]["resumed_sha256"] = a.digest(raw)
    files["shape-resume.json"] = a.canonical(r)


class CrossVendorTest(unittest.TestCase):
    def setUp(self):
        self.amd = fixture("AuthenticAMD")
        self.intel = fixture("GenuineIntel")
        self.identity, self.receipt = provenance()

    def compare(self):
        return a.compare(self.amd, self.intel, self.identity, self.receipt)

    def test_exact_match_and_fp32_control_mismatch(self):
        self.assertEqual(self.compare()["status"], "PASS_OBSERVED_PAIR")
        alter_trace(self.intel, "fp32-17", "weights")
        report = self.compare()
        self.assertEqual(report["status"], "PASS_OBSERVED_PAIR")
        self.assertEqual(report["results"]["fp32"]["matches"]["weights"], 95)
        self.assertEqual(report["results"]["fp32"]["first_difference_by_seed"]["17"]["weights"], 4)

    def test_one_wide_difference_fails_even_if_both_implementations_agree(self):
        for profile in a.PROFILES[1:]:
            alter_trace(self.intel, f"{profile}-17", "weights")
        self.assertEqual(self.compare()["status"], "FAIL_EXACT_MISMATCH")

    def test_wide_implementation_disagreement_rejected(self):
        alter_trace(self.intel, "fp64_sqrt_direct-17", "weights")
        with self.assertRaisesRegex(ValueError, "parity"):
            self.compare()

    def test_same_vendor_rejected(self):
        self.intel = fixture("AuthenticAMD")
        with self.assertRaisesRegex(ValueError, "CPU"):
            self.compare()

    def test_wheel_and_cpu_receipts_rejected(self):
        bad = a.parse(self.receipt)
        bad["lock_sha256"] = h("wrong")
        with self.assertRaisesRegex(ValueError, "wheel evidence"):
            a.compare(self.amd, self.intel, self.identity, a.canonical(bad))
        bad = a.parse(self.identity)
        bad["cpu"]["model"] = "999"
        with self.assertRaisesRegex(ValueError, "CPU identity"):
            a.compare(self.amd, self.intel, a.canonical(bad), self.receipt)

    def test_wrong_boundary_and_runtime_rejected(self):
        r = a.parse(self.intel["shape-resume.json"])
        r["results"]["fp32-17"]["boundary"]["weights"] = h("wrong")
        r["results"]["fp32-17"]["restored"]["weights"] = h("wrong")
        self.intel["shape-resume.json"] = a.canonical(r)
        with self.assertRaisesRegex(ValueError, "not bound"):
            self.compare()
        self.intel = fixture("GenuineIntel")
        r = a.parse(self.intel["shape-resume.json"])
        r["runtime"]["torch_threads"] = 2
        self.intel["shape-resume.json"] = a.canonical(r)
        with self.assertRaisesRegex(ValueError, "runtime"):
            self.compare()

    def test_missing_truncated_and_duplicate_files_rejected(self):
        del self.intel["fp32-17.jsonl"]
        with self.assertRaisesRegex(ValueError, "file set"):
            self.compare()
        self.intel = fixture("GenuineIntel")
        self.intel["fp32-17.jsonl"] = self.intel["fp32-17.jsonl"][:-1]
        with self.assertRaisesRegex(ValueError, "hash"):
            self.compare()
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            a.parse(b'{"step":1,"step":2}')

    def test_pinned_archive_refuses_untrusted_bytes_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "fake.zip"
            path.write_bytes(b"x" * a.BASE_SIZE)
            with self.assertRaisesRegex(ValueError, "digest"):
                a.pinned_baseline(path)
            link = root / "link.zip"
            link.symlink_to(path)
            with self.assertRaises(OSError):
                a.pinned_baseline(link)


if __name__ == "__main__":
    unittest.main()
