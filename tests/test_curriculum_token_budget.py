"""Exact extrema and pinned-artifact integration."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from scripts import audit_curriculum_token_budget as audit


def row(i,n):
    return {"row_sha256":format(i,"064x"),"supervised":n}


class BoundsTests(unittest.TestCase):
    def setUp(self):
        self.pool=[row(1,4),row(2,6),row(3,9),row(4,12)]

    def test_exact_bounds_exclude_shared(self):
        result=audit.bounds(self.pool,{row(4,12)["row_sha256"]},2,20)
        self.assertEqual(result["min_canonical_supervised_tokens"],10)
        self.assertEqual(result["max_canonical_supervised_tokens"],15)
        self.assertEqual(result["unavoidable_absolute_gap_lower_bound"],5)
        self.assertEqual(result["equal_response_token_status"],"IMPOSSIBLE_OUTSIDE_EXACT_BOUNDS")

    def test_inside_interval_not_proof(self):
        result=audit.bounds(self.pool,set(),2,11)
        self.assertEqual(result["equal_response_token_status"],"NOT_ESTABLISHED_WITHIN_BOUNDS")
        self.assertEqual(result["unavoidable_absolute_gap_lower_bound"],0)

    def test_extremum_witness(self):
        result=audit.bounds(self.pool,set(),2,21)
        self.assertEqual(result["equal_response_token_status"],"FEASIBLE_AT_EXTREMUM")
        self.assertEqual(result,audit.bounds(list(reversed(self.pool)),set(),2,21))

    def test_lower_bound_gap(self):
        self.assertEqual(audit.bounds(self.pool,set(),2,3)["unavoidable_absolute_gap_lower_bound"],7)

    def test_bad_pool(self):
        for pool,shared,count,target in [
                (self.pool+self.pool,set(),2,11),(self.pool,{"unknown"},2,11),
                (self.pool,set(),5,11),(self.pool,set(),0,11),
                (self.pool,set(),2,0),(self.pool+[row(5,0)],set(),2,11)]:
            with self.assertRaises(ValueError):
                audit.bounds(pool,shared,count,target)


@unittest.skipUnless(os.environ.get("SAGA_TOKEN_BOUND_DIR"),"Dedicated archive CI")
class IntegrationTests(unittest.TestCase):
    def test_actual_train_extrema(self):
        root=Path(os.environ["SAGA_TOKEN_BOUND_DIR"])
        args=SimpleNamespace(**{k:root/(k+".zip") for k in
            ("refinement","provenance","reference","boundary","readiness","pilot","parent","bound")},
            repo=Path.cwd())
        report=audit.build(args)
        self.assertEqual(report["canonical_train_rows_measured"],17080)
        self.assertEqual(report["candidate_rows_measured"],16)
        self.assertEqual(len(report["results"]),3)
        self.assertEqual(report["training_admission"],"NOT_AUTHORIZED")
        self.assertFalse(report["test_tokenization_or_scoring"])
        self.assertFalse(report["token_matching_schedule_selected"])
        for result in report["results"]:
            self.assertEqual(result["eligible_canonical_rows"],16840)
            self.assertEqual(result["shared_slots"],240)
            self.assertEqual(result["replacement_count"],16)
            self.assertGreaterEqual(result["max_canonical_supervised_tokens"],
                                    result["original_replacement_supervised_tokens"])
            self.assertGreaterEqual(result["unavoidable_absolute_gap_lower_bound"],0)


if __name__=="__main__":
    unittest.main()
