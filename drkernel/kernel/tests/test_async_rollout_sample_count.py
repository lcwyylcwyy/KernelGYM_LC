import pytest

from kernel.workers.rollout.sample_count import (
    resolve_rollout_sample_count,
)


def test_multi_turn_async_rollout_honors_batch_sample_count():
    assert resolve_rollout_sample_count({"n": 64}, configured_n=8) == 64


def test_multi_turn_async_rollout_defaults_to_configured_count():
    assert resolve_rollout_sample_count({}, configured_n=8) == 8


def test_multi_turn_async_rollout_rejects_non_positive_count():
    with pytest.raises(ValueError, match="must be positive"):
        resolve_rollout_sample_count({"n": 0}, configured_n=8)
