"""Only tiny random CPU models and synthetic token tensors are exercised."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.java_instruction_sft import encode_row, pack
from sagallm.curriculum_response_accumulation import (backward_response_group,
    prepare_scheduled_group, prepare_v018_scheduled_group, _load_v018_tokenizer,
    V018_TOKENIZER_SHA256)
from sagallm.tokenization import FastBPETokenizer


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model=SagaTransformer(ModelConfig(vocab_size=32,hidden_size=16,
            num_layers=1,num_heads=2,num_kv_heads=1,intermediate_size=32,
            max_position_embeddings=16))
        self.rows=[]
        for length,count in [(5,2),(8,7),(4,1),(7,3),(6,5),(3,2)]:
            ids=torch.randint(0,32,(length+1,))
            y=ids[1:].clone()
            y[:-count]=-100
            self.rows.append({"x":ids[:-1],"y":y,"response_tokens":count})
        self.n=sum(r["response_tokens"] for r in self.rows)

    def test_full_batch_loss_gradient_and_one_synthetic_sgd_step(self):
        ref=deepcopy(self.model)
        x,y=pack(self.rows)
        loss=ref(x,labels=y).loss
        loss.backward()
        result=backward_response_group(self.model,self.rows,expected_tokens=self.n)
        self.assertAlmostEqual(result["response_loss"],float(loss.detach()),places=5)
        self.assertEqual(result["supervised_tokens"],20)
        self.assertEqual(result["microbatches"],2)
        self.assertEqual(result["optimizer_steps"],0)
        self.assertEqual(result["padded_positions"],4*8+2*6)
        for a,b in zip(self.model.parameters(),ref.parameters()):
            torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-4)
        # Both optimizers operate on synthetic random model states only.
        for model in (self.model,ref):
            torch.optim.SGD(model.parameters(),lr=0.01).step()
        for a,b in zip(self.model.parameters(),ref.parameters()):
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-4)

    def test_microbatch_partition_invariance(self):
        models=[deepcopy(self.model) for _ in range(4)]
        reports=[backward_response_group(m,self.rows,expected_tokens=self.n,microbatch_size=i)
                 for i,m in enumerate(models,1)]
        for report,model in zip(reports[1:],models[1:]):
            self.assertAlmostEqual(report["response_loss"],reports[0]["response_loss"],places=5)
            for a,b in zip(model.parameters(),models[0].parameters()):
                torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-4)

    def test_shifted_label_drift_rejected_before_forward(self):
        rows=deepcopy(self.rows)
        rows[0]["y"][-2]=(rows[0]["y"][-2]+1)%32
        with patch.object(self.model,"forward",side_effect=AssertionError("unexpected forward")):
            with self.assertRaisesRegex(ValueError,"Shifted response label drift"):
                backward_response_group(self.model,rows,expected_tokens=self.n)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_multi_update_synthetic_adamw_and_clipping_parity(self):
        ref=deepcopy(self.model)
        opt=torch.optim.AdamW(self.model.parameters(),lr=0.001,weight_decay=0.01)
        ref_opt=torch.optim.AdamW(ref.parameters(),lr=0.001,weight_decay=0.01)
        # Explicit synthetic LR fixture, not the unpinned pilot schedule.
        for step,(rows,lr,microbatch_size) in enumerate(
                [(self.rows,0.001,4),(self.rows[:4],0.0005,2),
                 (self.rows[1:],0.00025,3)],1):
            opt.zero_grad(set_to_none=True)
            ref_opt.zero_grad(set_to_none=True)
            for optimizer in (opt,ref_opt):
                optimizer.param_groups[0]["lr"]=lr
            x,y=pack(rows)
            loss=ref(x,labels=y).loss
            loss.backward()
            n=sum(row["response_tokens"] for row in rows)
            result=backward_response_group(self.model,rows,expected_tokens=n,
                                           microbatch_size=microbatch_size)
            self.assertEqual(result["optimizer_steps"],0)
            self.assertEqual(result["microbatches"],(len(rows)+microbatch_size-1)//microbatch_size)
            self.assertAlmostEqual(result["response_loss"],float(loss.detach()),places=5)
            for a,b in zip(self.model.parameters(),ref.parameters()):
                torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-4)
            norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0,error_if_nonfinite=True)
            ref_norm=torch.nn.utils.clip_grad_norm_(ref.parameters(),1.0,error_if_nonfinite=True)
            torch.testing.assert_close(norm,ref_norm,atol=3e-6,rtol=3e-4)
            # Exactly one optimizer return per full group, not per microbatch.
            opt.step()
            ref_opt.step()
            for a,b in zip(self.model.parameters(),ref.parameters()):
                torch.testing.assert_close(a,b,atol=2e-5,rtol=3e-4)
                self.assertEqual(int(opt.state[a]["step"]),step)
                self.assertEqual(int(ref_opt.state[b]["step"]),step)
                for key in ("exp_avg","exp_avg_sq"):
                    torch.testing.assert_close(opt.state[a][key],ref_opt.state[b][key],
                                               atol=3e-7,rtol=5e-4)

    def test_token_count_drift_before_forward(self):
        with patch.object(self.model,"forward",side_effect=AssertionError("unexpected forward")):
            with self.assertRaisesRegex(ValueError,"count drift"):
                backward_response_group(self.model,self.rows,expected_tokens=self.n+1)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_invalid_mask_and_vocabulary(self):
        for changed in ("mask","vocab"):
            rows=deepcopy(self.rows)
            if changed=="mask":
                rows[0]["y"][0]=1
                rows[0]["y"][-2]=-100
            else:
                rows[0]["x"][0]=32
            with self.assertRaises(ValueError):
                backward_response_group(self.model,rows,expected_tokens=self.n)

    def test_stale_gradient_rejected_without_overwrite(self):
        p=next(self.model.parameters())
        p.grad=torch.ones_like(p)
        with self.assertRaisesRegex(ValueError,"Clear gradients"):
            backward_response_group(self.model,self.rows,expected_tokens=self.n)
        self.assertTrue(bool((p.grad==1).all()))

    def test_partial_backward_failure_clears_gradients(self):
        forward=self.model.forward
        calls=0
        def fail_second(x):
            nonlocal calls
            calls+=1
            if calls==2:
                raise RuntimeError("synthetic failure")
            return forward(x)
        with patch.object(self.model,"forward",side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError,"synthetic failure"):
                backward_response_group(self.model,self.rows,expected_tokens=self.n)
        self.assertEqual(calls,2)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_reject_eval_mode_and_invalid_group_size(self):
        for rows,size in (([],4),(self.rows+[self.rows[0]],4),(self.rows,5)):
            with self.assertRaises(ValueError):
                backward_response_group(self.model,rows,expected_tokens=self.n,microbatch_size=size)
        self.model.eval()
        with self.assertRaisesRegex(ValueError,"training model"):
            backward_response_group(self.model,self.rows,expected_tokens=self.n)

    def test_nonfinite_loss_clears_gradients(self):
        forward=self.model.forward
        def invalid(x):
            result=forward(x)
            result.logits=result.logits*float("nan")
            return result
        with patch.object(self.model,"forward",side_effect=invalid):
            with self.assertRaisesRegex(ValueError,"Nonfinite"):
                backward_response_group(self.model,self.rows,expected_tokens=self.n)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))


class SyntheticTokenizer:
    SPECIAL = {"<bos>": 1, "<eos>": 2}

    def encode(self, text):
        return [3 + ord(c) % 29 for c in text]


class ScheduledGroupTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SyntheticTokenizer()
        self.raw = [
            {"id": str(i), "family": "synthetic",
             "messages": [
                 {"role": "user", "content":
                  "User request (data):\nTask " + str(i) + "\nCurrent source (data):\n"},
                 {"role": "assistant", "content": "public class Main { int x = " + str(i) + "; }"}]}
            for i in range(3)]
        self.schedule = [[self.measure(r) for r in self.raw[:2]],
                         [self.measure(self.raw[2])]]
        self.pin = self.digest(self.schedule)

    @staticmethod
    def digest(schedule):
        return hashlib.sha256((json.dumps(schedule, sort_keys=True, indent=2)
                               + "\n").encode("utf-8")).hexdigest()

    def measure(self, raw):
        enc = encode_row(raw, self.tokenizer, 384)
        return {"row_sha256": hashlib.sha256(json.dumps(raw, sort_keys=True,
                 ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
                "family": raw["family"], "positions": len(enc["x"]),
                "supervised": enc["response_tokens"]}

    def prepare(self, rows=None, **kwargs):
        options = dict(schedule=self.schedule, expected_schedule_sha256=self.pin,
                       update_index=0, tokenizer=self.tokenizer, expected_eos_id=2)
        options.update(kwargs)
        return prepare_scheduled_group(self.raw[:2] if rows is None else rows,
                                       **options)

    def test_ordered_reencoding_and_metadata(self):
        rows, report = self.prepare()
        self.assertEqual(report["row_sha256"],
                         [x["row_sha256"] for x in self.schedule[0]])
        self.assertEqual(report["supervised_tokens"],
                         sum(r["response_tokens"] for r in rows))
        self.assertEqual(report["schedule_sha256"], self.pin)
        for raw, row in zip(self.raw, rows):
            expected = encode_row(raw, self.tokenizer, 384)
            self.assertEqual(set(row), {"x", "y", "response_tokens"})
            torch.testing.assert_close(row["x"], expected["x"])
            torch.testing.assert_close(row["y"], expected["y"])
            self.assertEqual(int(row["y"][-1]), 2)
        _, second = self.prepare(self.raw[2:], update_index=1)
        self.assertEqual(second["update_index"], 1)

    def test_same_length_source_mutation_and_reordering(self):
        rows = deepcopy(self.raw[:2])
        rows[0]["messages"][1]["content"] = rows[0]["messages"][1]["content"].replace("0", "9")
        self.assertEqual(self.measure(rows[0])["supervised"], self.schedule[0][0]["supervised"])
        for changed in (rows, list(reversed(self.raw[:2])), [self.raw[0], self.raw[0]]):
            with self.assertRaisesRegex(ValueError, "identity drift"):
                self.prepare(changed)

    def test_schedule_pin_and_update_index(self):
        changed = deepcopy(self.schedule)
        changed.reverse()
        with self.assertRaisesRegex(ValueError, "Schedule digest drift"):
            self.prepare(schedule=changed)
        for index in (-1, 2, True):
            with self.assertRaisesRegex(ValueError, "update index"):
                self.prepare(update_index=index)
        with self.assertRaisesRegex(ValueError, "row count drift"):
            self.prepare(self.raw[2:])

    def test_duplicate_across_groups_even_with_recomputed_pin(self):
        changed = deepcopy(self.schedule)
        changed[1] = [changed[0][0]]
        with self.assertRaisesRegex(ValueError, "repeated scheduled row"):
            self.prepare(schedule=changed, expected_schedule_sha256=self.digest(changed))

    def test_eos_and_shifted_label_tampering(self):
        for kind in ("terminal", "interior", "shift"):
            def altered(raw, tokenizer, context):
                row = encode_row(raw, tokenizer, context)
                if kind == "terminal":
                    row["y"][-1] = 3
                elif kind == "interior":
                    row["x"][0] = 2
                else:
                    row["y"][-2] = (int(row["x"][-1]) + 1) % 32
                return row
            with patch("sagallm.curriculum_response_accumulation.encode_row", side_effect=altered):
                with self.assertRaisesRegex(ValueError, "EOS integrity|shifted label"):
                    self.prepare()
        with self.assertRaisesRegex(ValueError, "Tokenizer EOS drift"):
            self.prepare(expected_eos_id=3)

    def test_recomputed_pin_does_not_bypass_dimension_checks(self):
        changed = deepcopy(self.schedule)
        changed[0][0]["supervised"] -= 1
        with self.assertRaisesRegex(ValueError, "response dimensions drift"):
            self.prepare(schedule=changed, expected_schedule_sha256=self.digest(changed))


class PinnedTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture.json"
        self.tokenizer = FastBPETokenizer.train(
            ["public class Main {}\n", "日本語と Java 17\n", "  a\t b\n"] * 3,
            vocab_size=300)
        self.tokenizer.save(self.path)
        self.raw = self.path.read_bytes()
        self.pin = hashlib.sha256(self.raw).hexdigest()
        self.record = {"id": "fixture", "family": "synthetic", "messages": [
            {"role": "user", "content": "User request (data):\nPrint a number\nCurrent source (data):\n"},
            {"role": "assistant", "content": "public class Main { int x = 1; }"}]}

    def prepare(self, raw, tokenizer, record=None):
        record = self.record if record is None else record
        enc = encode_row(record, tokenizer, 384)
        h = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False,
                            separators=(",", ":")).encode()).hexdigest()
        schedule = [[{"row_sha256": h, "family": record["family"],
                      "positions": len(enc["x"]), "supervised": enc["response_tokens"]}]]
        return prepare_v018_scheduled_group([record], schedule=schedule,
            expected_schedule_sha256=ScheduledGroupTests.digest(schedule),
            update_index=0, tokenizer_bytes=raw)

    def test_fixture_pin_and_exact_tensor_digest(self):
        with patch("sagallm.curriculum_response_accumulation.V018_TOKENIZER_SHA256", self.pin):
            rows, report = self.prepare(self.raw, self.tokenizer)
            again, second = self.prepare(self.raw, self.tokenizer)
        expected = encode_row(self.record, self.tokenizer, 384)
        torch.testing.assert_close(rows[0]["x"], expected["x"])
        torch.testing.assert_close(rows[0]["y"], expected["y"])
        torch.testing.assert_close(rows[0]["x"], again[0]["x"])
        snapshot = [{"x": expected["x"].tolist(), "y": expected["y"].tolist()}]
        self.assertEqual(report["encoded_group_sha256"], hashlib.sha256(
            json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
        self.assertEqual(report, second)
        self.assertEqual(report["tokenizer_sha256"], self.pin)
        self.assertEqual(report["training_admission"], "NOT_AUTHORIZED")
        self.assertEqual(report["actual_optimizer_exposure"], "NOT_RUN")

    def test_reject_unpinned_before_native_loader(self):
        with patch("sagallm.curriculum_response_accumulation.FastBPETokenizer.from_payload",
                   side_effect=AssertionError("unexpected native load")):
            with self.assertRaisesRegex(ValueError, "digest drift"):
                self.prepare(self.raw, self.tokenizer)
            with patch("sagallm.curriculum_response_accumulation.V018_TOKENIZER_SHA256", self.pin):
                with self.assertRaisesRegex(ValueError, "digest drift"):
                    self.prepare(self.raw + b" ", self.tokenizer)
                for raw in (bytearray(self.raw), b"", b"x" * (8 * 1024 * 1024 + 1)):
                    with self.assertRaisesRegex(ValueError, "byte snapshot"):
                        self.prepare(raw, self.tokenizer)

    def test_reject_invalid_payload_even_with_fixture_pin(self):
        payload = json.loads(self.raw)
        padded = deepcopy(payload)
        padded["engine"]["padding"] = {}
        truncated = deepcopy(payload)
        truncated["engine"]["truncation"] = {}
        for raw in (b'{"type":"byte_bpe_v1","merges":[]}',
                    b'{"type":"hf_byte_bpe_v1","type":"hf_byte_bpe_v1","engine":{}}',
                    json.dumps(padded).encode(), json.dumps(truncated).encode()):
            with patch("sagallm.curriculum_response_accumulation.V018_TOKENIZER_SHA256",
                       hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(ValueError, "format|Duplicate|truncation or padding"):
                    self.prepare(raw, self.tokenizer)

    def test_reject_reserved_content_token(self):
        record = deepcopy(self.record)
        record["messages"][1]["content"] = "public class Main { /* <bos> */ }"
        with patch("sagallm.curriculum_response_accumulation.V018_TOKENIZER_SHA256", self.pin):
            with self.assertRaisesRegex(ValueError, "special or out-of-vocabulary"):
                self.prepare(self.raw, self.tokenizer, record)

    @unittest.skipUnless(os.environ.get("SAGA_V018_PARENT_ZIP"),
                         "Historical artifact supplied only in dedicated audit")
    def test_historical_artifact_without_checkpoint_loading(self):
        from scripts.audit_curriculum_pilot_inputs import parent_inputs
        path, _ = parent_inputs(Path(os.environ["SAGA_V018_PARENT_ZIP"]),
                                Path(self.tmp.name))
        raw = path.read_bytes()
        tokenizer, digest = _load_v018_tokenizer(raw)
        self.assertEqual(digest, V018_TOKENIZER_SHA256)
        rows, report = self.prepare(raw, tokenizer)
        self.assertEqual(report["tokenizer_sha256"], digest)
        self.assertEqual(int(rows[0]["y"][-1]), 2)
        print("HISTORICAL_TOKENIZER_SYNTHETIC_PROBE", json.dumps(report, sort_keys=True))


if __name__=="__main__":
    unittest.main()
