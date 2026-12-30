"""Run-local opt-in for already running single-turn clients without a probe field."""

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

from kernelgym.schema import KernelEvaluationTask


@lru_cache(maxsize=1)
def _read_policy(path: Path, revision: int) -> tuple[str, frozenset[str]]:
    namespace, *hashes = path.read_text(encoding="ascii").splitlines()
    return namespace, frozenset(hashes)


def training_probe_requested(task: KernelEvaluationTask) -> bool:
    """Match a specific local pool, legacy training ID convention and exact train sources."""
    namespace = os.environ.get("REDIS_KEY_PREFIX", "")
    directory = os.environ.get("LOG_DIR")
    if not (
        directory
        and namespace.startswith("rlsplit_correct_")
        and task.run_performance is False
        and task.run_correctness is True
        and task.backend == "triton"
        and task.num_correct_trials == 5
        and task.reference_code
        and "BatchNorm" in task.reference_code
        and re.fullmatch(r"parallel_task_[0-9]{6,}_[0-9a-f]{8}", task.base_task_id)
        and task.task_id == task.base_task_id + "_kernel"
    ):
        return False
    policy = Path(directory) / "bn-training-v1.allowlist"
    try:
        owner, hashes = _read_policy(policy, policy.stat().st_mtime_ns)
    except (OSError, ValueError):
        return False
    return owner == namespace and hashlib.sha256(
        task.reference_code.strip().encode("utf-8")
    ).hexdigest() in hashes
