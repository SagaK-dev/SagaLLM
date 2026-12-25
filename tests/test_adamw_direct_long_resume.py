"""Experimental long-horizon direct optimizer and receipt regressions."""
import random

import pytest
import torch

from scripts import adamw_direct_long_resume as long
from scripts.adamw_resume import compare
from scripts.adamw_shape_resume import MAX_DIRECT_STEPS, MAX_STEPS, direct_step, LR


@pytest.fixture(autouse=True)
def preserve_rng():
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(state)


def test_direct_restart_crosses_random_sampling_boundary(tmp_path):
    full = long.segment(17, 0, 67)
    cp = tmp_path / "middle.pt"
    prefix = long.segment(17, 0, 65, save=cp)
    tail = long.segment(17, 65, 67, source=cp)
    result = compare(full, prefix, tail)
    assert result["continuous_sha256"] == result["resumed_sha256"]
    with pytest.raises(ValueError, match="identity"):
        long.segment(29, 65, 67, source=cp)


def test_expanded_step_only_applies_to_fixed_direct_diagnostic():
    assert MAX_STEPS == 256 and MAX_DIRECT_STEPS == 2048
    model = torch.nn.Linear(4, 1, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, foreach=False, fused=False)
    model.weight.grad = torch.ones_like(model.weight)
    direct_step(opt, 1)
    opt.state[model.weight]["step"].fill_(2047)
    direct_step(opt, 2048)
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="profile"):
        direct_step(opt, 2049)
    assert torch.equal(before, model.weight)


def test_invalid_receipt_rejected_before_trace_comparison():
    with pytest.raises(ValueError, match="hash"):
        long.validate_trace(b"", {"continuous_sha256": "a" * 64, "resumed_sha256": "a" * 64,
                                  "boundary": {}, "restored": {}, "final": {}})


def test_unpinned_reference_rejected(tmp_path):
    p = tmp_path / "bad.zip"
    p.write_bytes(b"x" * long.REFERENCES["intel"]["size"])
    with pytest.raises(ValueError, match="SHA-256"):
        long.read_reference(p, long.REFERENCES["intel"])
