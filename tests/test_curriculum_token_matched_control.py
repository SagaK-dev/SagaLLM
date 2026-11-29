"""Exact subset witnesses, update-wise accounting and archived replay."""
import itertools
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from scripts import audit_curriculum_token_matched_control as audit
from scripts import audit_curriculum_pilot_design as pilot


def row(i,n,positions=None):
    return {"row_sha256":format(i,"064x"),"supervised":n,
            "positions":positions or n+4,"family":"f"+str(i%3)}


class SubsetTests(unittest.TestCase):
    def test_minimum_cardinality(self):
        pool=[row(1,3),row(2,4),row(3,6),row(4,7),row(5,10)]
        chosen=audit.exact_subset(pool,13,set())
        self.assertEqual(len(chosen),2)
        self.assertEqual(sum(r["supervised"] for r in chosen),13)
        self.assertEqual(chosen,audit.exact_subset(list(reversed(pool)),13,set()))

    def test_no_reuse_or_excluded_rows(self):
        pool=[row(1,4),row(2,4),row(3,7)]
        self.assertIsNone(audit.exact_subset(pool,12,set()))
        self.assertIsNone(audit.exact_subset(pool,8,{pool[0]["row_sha256"]}))
        self.assertEqual(len(audit.exact_subset(pool,8,set())),2)

    def test_bounded_representatives_against_exhaustive(self):
        pool=[row(i+1,n) for i,n in enumerate([2,2,3,4,4,5,8])]
        for target in range(1,30):
            sizes=[k for k in range(1,len(pool)+1)
                   if any(sum(r["supervised"] for r in group)==target
                          for group in itertools.combinations(pool,k))]
            result=audit.exact_subset(pool,target,set())
            self.assertEqual(None if result is None else len(result),
                             min(sizes) if sizes else None)

    def test_invalid_target(self):
        for target in (0,385,True,1.0):
            with self.assertRaises(ValueError):
                audit.exact_subset([row(1,2)],target,set())

    def test_padding_and_microbatch_accounting(self):
        groups=[[row(i,2,8)] for i in range(64)]
        groups[0]=[row(100+i,2,10+i) for i in range(5)]
        m=audit.group_metrics(groups)
        self.assertEqual(m["updates"],64)
        self.assertEqual(m["rows"],68)
        self.assertEqual(m["microbatches"],65)
        self.assertEqual(m["padded_positions"],63*8+4*13+14)


@unittest.skipUnless(os.environ.get("SAGA_TOKEN_MATCH_DIR"),"Dedicated archive CI")
class IntegrationTests(unittest.TestCase):
    def test_actual_pinned_witnesses(self):
        root=Path(os.environ["SAGA_TOKEN_MATCH_DIR"])
        args=SimpleNamespace(**{k:root/(k+".zip") for k in
            ("refinement","provenance","reference","boundary","readiness","pilot","parent","bound","feasibility")},
            repo=Path.cwd())
        report=audit.build(args)
        self.assertEqual(report["canonical_train_rows"],17080)
        self.assertEqual(report["candidate_rows"],16)
        self.assertEqual(len(report["results"]),3)
        self.assertEqual(report["training_admission"],"NOT_AUTHORIZED")
        self.assertFalse(report["adopted_for_training"])
        self.assertFalse(report["training_performed"])
        for result in report["results"]:
            if result["status"]=="EXACT_UPDATE_WISE_TOKEN_WITNESS":
                self.assertEqual(result["shared_canonical_rows"],240)
                self.assertEqual(result["matched_replacements"],16)
                self.assertEqual(result["token_matched_control"]["updates"],64)
                self.assertEqual(result["delta_matched_control_minus_treatment"]["supervised_tokens"],0)
                self.assertGreater(result["token_matched_control"]["rows"],256)
            else:
                self.assertEqual(result["status"],"SEQUENTIAL_WITNESS_SEARCH_BLOCKED")
                self.assertFalse(result["global_infeasibility_proven"])


if __name__=="__main__":
    unittest.main()
