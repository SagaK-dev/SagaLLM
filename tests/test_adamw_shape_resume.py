"""Local exact arithmetic/reference parity and fail-closed configuration."""
import pytest
import torch

from scripts.adamw_resume import update
from scripts.adamw_shape_resume import LR, compare_wide, direct_step, run


def trial():
    model = torch.nn.Linear(17, 3, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.arange(51, dtype=torch.float32).reshape(3, 17) / 50 - 0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, foreach=False, fused=False)
    return model, opt


def test_direct_matches_observed_wide_multiple_steps():
    a, oa = trial()
    b, ob = trial()
    g = torch.Generator().manual_seed(17)
    for step in range(1, 17):
        grad = torch.randn(a.weight.shape, generator=g)
        grad[0, 0] = 0
        a.weight.grad = grad.clone()
        b.weight.grad = grad.clone()
        update(a, oa, "fp64_sqrt")
        direct_step(ob, step)
        assert torch.equal(a.weight, b.weight)
        for k, v in oa.state[a.weight].items():
            assert torch.equal(v, ob.state[b.weight][k])


def test_direct_rejects_bad_options_and_cursor_before_mutation():
    model, opt = trial()
    model.weight.grad = torch.ones_like(model.weight)
    before = model.weight.detach().clone()
    opt.param_groups[0]["lr"] *= 2
    with pytest.raises(ValueError, match="options"):
        direct_step(opt, 1)
    assert not opt.state and torch.equal(model.weight, before)
    opt.param_groups[0]["lr"] = LR
    direct_step(opt, 1)
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="cursor"):
        direct_step(opt, 3)
    assert torch.equal(model.weight, before)


def test_reference_comparison_rejects_any_difference():
    full = {"fp64_sqrt-17": ({}, b"a", {}), "fp64_sqrt_direct-17": ({}, b"a", {})}
    compare_wide(full, [17])
    full["fp64_sqrt_direct-17"] = ({}, b"b", {})
    with pytest.raises(ValueError, match="differs"):
        compare_wide(full, [17])


def test_invalid_schedule_does_not_create_output(tmp_path):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="schedule"):
        run(output, 10, 8, (17,))
    assert not output.exists()
