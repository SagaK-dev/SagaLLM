"""Small checks for AdamW observation and the isolated sqrt experiment."""
import pytest
import torch

from scripts.diagnose_adamw import AdamWStep, tensor_pin


def trial():
    model = torch.nn.Linear(4, 1, bias=False)
    p = model.weight
    with torch.no_grad():
        p.copy_(torch.tensor([[0.3, -0.1, 0.0, 0.25]]))
    p.grad = torch.tensor([[0.125, -0.035, 0.0, 0.014]])
    return model, torch.optim.AdamW(model.parameters(), lr=4e-5, foreach=False, fused=False)


@pytest.mark.parametrize("wide", [False, True])
def test_adamw_intermediates_and_update(wide):
    reference, plain = trial()
    model, opt = trial()
    p = model.weight
    expected = p.detach().clone()
    plain.step()
    with AdamWStep(wide=wide, capture=True) as probe:
        opt.step()
    stages = probe.check(model, opt)["weight"]
    group = opt.param_groups[0]
    beta1, beta2 = group["betas"]
    state = plain.state[reference.weight]
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(state[key], opt.state[p][key])

    expected.mul_(1 - group["lr"] * group["weight_decay"])
    assert stages["decayed"] == tensor_pin(expected)
    second = state["exp_avg_sq"]
    root = second.double().sqrt().float() if wide else second.sqrt()
    denom = (root / (1 - beta2)**0.5).add_(group["eps"])
    assert stages["sqrt"] == tensor_pin(root)
    assert stages["denominator"] == tensor_pin(denom)
    expected.addcdiv_(state["exp_avg"], denom, value=-group["lr"] / (1 - beta1))
    assert stages["updated"] == tensor_pin(expected) == tensor_pin(p)
    if not wide:
        assert torch.equal(p, reference.weight)


def test_missing_observations_are_not_an_exact_match():
    model, opt = trial()
    opt.step()
    with pytest.raises(ValueError, match="square root inputs"):
        AdamWStep(wide=True, capture=False).check(model, opt)
    with pytest.raises(ValueError, match="finite"):
        tensor_pin(torch.tensor([float("nan")]))
