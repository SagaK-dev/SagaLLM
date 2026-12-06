"""Synthetic contract tests; historical replay is a separate read-only CI step."""
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.curriculum_update_trace import (CurriculumUpdateTrace, prepared_entry,
    traced_update, verify_trace, plan_pin)
from scripts import audit_curriculum_execution_contract as contract
from scripts import audit_curriculum_pilot_design as pilot
from scripts import audit_curriculum_token_matched_control as matched
from scripts import audit_v018_training as historical


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.groups = []
        self.raw = {}
        self.encoded = {}
        for i in range(64):
            h = f"{i+1:064x}"
            self.raw[h] = {"fixture": i}
            x = torch.tensor([1, 4+i%20, 5])
            y = torch.tensor([-100, 5, 2])
            self.encoded[h] = [{"x": x, "y": y, "response_tokens": 2}]
            self.groups.append([{"row_sha256": h, "family": "fixture",
                                 "positions": 3, "supervised": 2}])
        self.source = {"seed": 17, "original_control": matched.group_metrics(self.groups),
            "treatment": matched.group_metrics(self.groups),
            "token_matched_control": matched.group_metrics(self.groups),
            "treatment_update_groups_sha256": pilot.digest(self.groups),
            "matched_control_mapping_sha256": pilot.digest(self.groups),
            "per_update_token_counts_sha256": pilot.digest([2]*64)}
        self.original = pilot.digest([g[0] for g in self.groups])

    def prepare(self, raw, **kwargs):
        i = raw[0]["fixture"]
        h = f"{i+1:064x}"
        rows = self.encoded[h]
        entry, _ = prepared_entry(rows,[h],4)
        return rows, {"encoded_group_sha256": entry["encoded_group_sha256"],
            "row_sha256": [h], "update_index": i, "supervised_tokens": 2,
            "sequence_positions": 3, "tokenizer_sha256": historical.TOKENIZER,
            "tokenizer_runtime_version": "synthetic", "tokenizer_vocab_size": 32}

    def bind(self, arm=contract.ARMS[0], groups=None, source=None):
        with patch.object(contract,"prepare_v018_scheduled_group",side_effect=self.prepare):
            return contract.bind_arm(17,arm,self.groups if groups is None else groups,
                self.raw,b"fixture",self.source if source is None else source,self.original)

    def test_arm_identity_and_d7_d8_binding(self):
        items = [self.bind(arm) for arm in contract.ARMS]
        self.assertEqual(len({c["contract_sha256"] for c in items}),3)
        self.assertTrue(all(c["trace_plan_sha256"] == plan_pin(c["trace_plan"]) for c in items))
        self.assertTrue(all(len(c["trace_plan"]) == 64 for c in items))
        self.assertTrue(all(c["per_update_lr"] == [0.00004]*64 for c in items))
        self.assertTrue(all(c["training_admission"] == "NOT_AUTHORIZED" for c in items))

    def test_wrong_schedule_and_metrics_rejected(self):
        for arm in contract.ARMS:
            with self.assertRaisesRegex(ValueError,"schedule drift"):
                self.bind(arm, list(reversed(self.groups)))
        changed = deepcopy(self.source)
        changed["original_control"]["padded_positions"] += 1
        with self.assertRaisesRegex(ValueError,"metrics drift"):
            self.bind(source=changed)

    def test_paired_budget_pin_rejected(self):
        changed = deepcopy(self.source)
        changed["per_update_token_counts_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"Paired token budget drift"):
            self.bind(contract.ARMS[1],source=changed)

    def test_bound_trace_wrong_lr_before_forward_and_replay(self):
        c = self.bind()
        torch.manual_seed(17)
        model = SagaTransformer(ModelConfig(vocab_size=32,hidden_size=16,num_layers=1,
            num_heads=2,num_kv_heads=1,intermediate_size=32,max_position_embeddings=16))
        opt = torch.optim.AdamW(model.parameters(),lr=0.001)
        h = self.groups[0][0]["row_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trace.jsonl"
            with CurriculumUpdateTrace(path,c["trace_plan"],contract_sha256=c["contract_sha256"],
                                       expected_lrs=c["per_update_lr"]) as trace:
                with patch.object(model,"forward",side_effect=AssertionError("unexpected forward")):
                    with self.assertRaisesRegex(ValueError,"learning rate drift"):
                        traced_update(model,opt,trace,self.encoded[h],[h])
                self.assertEqual(len(trace.events),1)
                opt.param_groups[0]["lr"]=0.00004
                traced_update(model,opt,trace,self.encoded[h],[h])
                trace.stop()
                result=contract.verify_trace_contract(c,trace.events,
                    expected_contract_sha256=c["contract_sha256"])
                self.assertEqual(result["optimizer_returns"],1)
                other=self.bind(contract.ARMS[1])
                with self.assertRaisesRegex(ValueError,"header drift"):
                    contract.verify_trace_contract(other,trace.events,
                        expected_contract_sha256=other["contract_sha256"])
                changed=deepcopy(c)
                changed["seed"]=29
                with self.assertRaisesRegex(ValueError,"digest drift"):
                    contract.verify_trace_contract(changed,trace.events,
                        expected_contract_sha256=c["contract_sha256"])
            self.assertEqual(verify_trace(path,c["trace_plan"],contract_sha256=c["contract_sha256"],
                expected_lrs=c["per_update_lr"])["optimizer_returns"],1)


if __name__ == "__main__":
    unittest.main()
