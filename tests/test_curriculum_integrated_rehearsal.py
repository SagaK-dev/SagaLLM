"""Synthetic rehearsal invariants; full 64-step repetitions run in dedicated CI."""
from pathlib import Path
import tempfile
import zipfile
import unittest

from scripts import audit_curriculum_integrated_rehearsal as r
from scripts import audit_curriculum_f5_evidence as evidence
from sagallm.curriculum_update_trace import prepared_entry, plan_pin


class RehearsalTests(unittest.TestCase):
    def test_fixture_budget_and_reproduction(self):
        groups,ids=r.fixtures(17)
        other,other_ids=r.fixtures(17)
        self.assertEqual(ids,other_ids)
        plan=[prepared_entry(g,h,4)[0] for g,h in zip(groups,ids)]
        self.assertEqual(plan,[prepared_entry(g,h,4)[0] for g,h in zip(other,other_ids)])
        self.assertEqual(len(plan),64)
        self.assertEqual(sum(len(g) for g in groups),320)
        self.assertEqual(sum((len(g)+3)//4 for g in groups),96)
        self.assertEqual(len(plan_pin(plan)),64)
        self.assertNotEqual(ids,r.fixtures(29)[1])

    def test_validation_selection_and_tie(self):
        records=[{"update":s,"loss":2.0} for s in r.VALIDATE]
        self.assertEqual(r.select_validation(records)["update"],0)
        records[2]["loss"]=1.0
        records[3]["loss"]=1.0
        self.assertEqual(r.select_validation(records)["update"],32)

    def test_incomplete_or_nonfinite_validation_denied(self):
        records=[{"update":s,"loss":2.0} for s in r.VALIDATE]
        with self.assertRaisesRegex(ValueError,"Incomplete or nonfinite"):
            r.select_validation(records[:-1])
        records[-1]["loss"]=float("nan")
        with self.assertRaisesRegex(ValueError,"Incomplete or nonfinite"):
            r.select_validation(records)
        with self.assertRaisesRegex(ValueError,"Invalid synthetic split"):
            r.evaluation_rows("test")

    def test_archived_evidence_digest_and_member_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"archive.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("metadata.json",b"{}")
            raw=p.read_bytes()
            members={"metadata.json":evidence.digest(b"{}")}
            self.assertEqual(evidence.read_bundle(p,size=len(raw),
                zip_sha=evidence.digest(raw),members=members),{"metadata.json":b"{}"})
            with self.assertRaisesRegex(ValueError,"member digest drift"):
                evidence.read_bundle(p,size=len(raw),zip_sha=evidence.digest(raw),
                                     members={"metadata.json":"0"*64})
            with self.assertRaisesRegex(ValueError,"member set drift"):
                evidence.read_bundle(p,size=len(raw),zip_sha=evidence.digest(raw),members={})
            with self.assertRaisesRegex(ValueError,"archive digest drift"):
                evidence.read_bundle(p,size=len(raw),zip_sha="0"*64,members=members)


if __name__=="__main__":
    unittest.main()
