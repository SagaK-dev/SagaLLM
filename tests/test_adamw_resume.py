"""Exercise the synthetic checkpoint boundary just after sampling begins."""
import random

import pytest
import torch

from scripts.adamw_resume import PROFILES, compare, segment, update


@pytest.fixture(autouse=True)
def preserve_rng():
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(state)


@pytest.mark.parametrize("profile", PROFILES)
def test_exact_restart_after_random_draw(tmp_path, profile):
    path = tmp_path / "middle.pt"
    full = segment(17, profile, 0, 67)
    prefix = segment(17, profile, 0, 65, save=path)
    tail = segment(17, profile, 65, 67, source=path)
    result = compare(full, prefix, tail)
    assert result["continuous_sha256"] == result["resumed_sha256"]
    with pytest.raises(ValueError, match="sequence"):
        compare(full, prefix, (tail[0], tail[1][1:], tail[2]))
    with pytest.raises(ValueError, match="boundary"):
        compare(full, prefix, ({**tail[0], "rng": "changed"}, tail[1], tail[2]))


def test_checkpoint_cannot_change_profile_seed_or_cursor(tmp_path):
    path = tmp_path / "middle.pt"
    segment(17, "fp32", 0, 1, save=path)
    for seed, profile, step in [(17, "fp64_sqrt", 1), (29, "fp32", 1), (17, "fp32", 2)]:
        with pytest.raises(ValueError, match="Checkpoint"):
            segment(seed, profile, step, 3, source=path)
    with pytest.raises(ValueError, match="Unknown arithmetic"):
        update(None, None, "other")
