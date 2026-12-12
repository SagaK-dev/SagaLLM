import pytest
import torch
from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer


def test_forward_backward_and_shape():
    torch.manual_seed(10)
    cfg = ModelConfig.load('configs/model/tiny.yaml')
    model = SagaTransformer(cfg)
    x = torch.randint(4, cfg.vocab_size, (2, 6))
    result = model(x, labels=x)
    assert result.logits.shape == (2, 6, cfg.vocab_size)
    result.loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_causal_attention_no_future_leak():
    torch.manual_seed(42)
    cfg = ModelConfig.load('configs/model/tiny.yaml')
    model = SagaTransformer(cfg).eval()
    x = torch.randint(4, cfg.vocab_size, (1, 8))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        left = model(x).logits[:, :-1]
        right = model(y).logits[:, :-1]
    torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)


def test_kv_cache_matches_full_prefill():
    torch.manual_seed(2)
    cfg = ModelConfig.load('configs/model/tiny.yaml')
    model = SagaTransformer(cfg).eval()
    x = torch.randint(4, cfg.vocab_size, (2, 7))
    with torch.no_grad():
        full = model(x).logits
        past = model(x[:, :3], use_cache=True)
        rest = model(x[:, 3:], past_key_values=past.past_key_values, use_cache=True)
    torch.testing.assert_close(rest.logits, full[:, 3:], atol=2e-5, rtol=2e-5)


def test_generate_greedy_reproducible():
    cfg = ModelConfig.load('configs/model/tiny.yaml')
    model = SagaTransformer(cfg).eval()
    x = torch.tensor([[1, 6, 12]], dtype=torch.long)
    assert torch.equal(model.generate(x, max_new_tokens=4, temperature=0),
                       model.generate(x, max_new_tokens=4, temperature=0))


def test_nucleus_sampling_and_nonfinite_temperature():
    model = SagaTransformer(ModelConfig.load('configs/model/tiny.yaml')).eval()
    prompt = torch.tensor([[1, 6, 12]])
    # The smallest nucleus always contains the most probable token.
    greedy = model.generate(prompt, max_new_tokens=3, temperature=0)
    assert torch.equal(greedy, model.generate(prompt, max_new_tokens=3, top_p=1e-8))
    for invalid in (float('inf'), float('nan')):
        with pytest.raises(ValueError, match="sampling"):
            model.generate(prompt, temperature=invalid)


@pytest.mark.parametrize("training", [True, False])
def test_generate_restores_mode_on_success_and_timeout(training):
    model = SagaTransformer(ModelConfig.load("configs/model/tiny.yaml")).train(training)
    model.blocks[0].train(not training)
    modes = [m.training for m in model.modules()]
    prompt = torch.tensor([[1, 6]])
    with pytest.raises(TimeoutError):
        model.generate(prompt, max_new_tokens=1, deadline_monotonic=-1)
    assert [m.training for m in model.modules()] == modes
    model.generate(prompt, max_new_tokens=1, temperature=0)
    assert [m.training for m in model.modules()] == modes
