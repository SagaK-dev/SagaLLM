"""Only tiny random CPU models and synthetic token tensors are exercised."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.java_instruction_sft import pack
from sagallm.curriculum_response_accumulation import backward_response_group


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


if __name__=="__main__":
    unittest.main()
