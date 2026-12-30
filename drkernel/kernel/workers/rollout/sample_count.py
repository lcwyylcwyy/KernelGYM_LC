from collections.abc import Mapping
from typing import Any


def resolve_rollout_sample_count(
    meta_info: Mapping[str, Any], configured_n: int
) -> int:
    """Resolve a per-batch rollout count while preserving the configured default."""
    rollout_n = int(meta_info.get("n", configured_n))
    if rollout_n < 1:
        raise ValueError(f"rollout sample count must be positive, got {rollout_n}")
    return rollout_n
