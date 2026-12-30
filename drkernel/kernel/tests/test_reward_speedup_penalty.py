"""Unit tests for KernelRewardClient.calculate_reward_speedup_penalty.

KernelRewardClient.__init__ spawns Ray actors, so tests bind the unbound
methods onto a plain namespace stub instead of instantiating the class.
Run: cd drkernel && /home/lingc1/anaconda3/envs/drk/bin/python -m pytest kernel/tests/test_reward_speedup_penalty.py -v
(or: python kernel/tests/test_reward_speedup_penalty.py)
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # drkernel/

from kernel.rewards.reward_client import KernelRewardClient


def make_stub():
    ns = types.SimpleNamespace()
    ns.penalty_score = 0.0
    ns.init_correct_weight = 0.5
    ns.init_performance_weight = 0.5
    ns.speedup_eps = 0.01
    ns.speedup_reward_upper_bound = 3.0
    ns.speedup_reward_lower_bound = 0.0
    ns.reward_config = types.SimpleNamespace(
        reward_policy=types.SimpleNamespace(
            penalties={
                "penalty_score": 0.0,
                "compilation_fail": -0.5,
                "correctness_fail": -0.3,
                "decoy_penalty": -1.0,
            }
        ),
        coverage_reward=types.SimpleNamespace(enable=False, weight=0.25),
    )
    ns.calculate_reward_speedup = types.MethodType(
        KernelRewardClient.calculate_reward_speedup, ns
    )
    ns.compute_coverage_reward = lambda result: {
        "coverage": 0.0,
        "num_custom_kernel": 0,
        "num_total_kernels": 0,
        "custom_kernel_cuda_time_in_profiling_us": 0,
        "total_kernel_run_time_in_profiling_us": 0,
    }
    ns.calculate_reward_speedup_penalty = types.MethodType(
        KernelRewardClient.calculate_reward_speedup_penalty, ns
    )
    return ns


def test_resolvable_by_name():
    # _get_reward_func silently falls back on a bad name; guard the attr exists.
    assert callable(getattr(KernelRewardClient, "calculate_reward_speedup_penalty"))


def test_infra_failure_stays_zero():
    r = make_stub().calculate_reward_speedup_penalty({"status": "failed", "error": "server down"})
    assert r["reward"] == 0.0
    assert r["correctness"] is False


def test_decoy_negative():
    r = make_stub().calculate_reward_speedup_penalty({"status": "completed", "decoy_kernel": True})
    assert r["reward"] == -1.0
    assert r["score"] == -1.0


def test_compile_fail_negative():
    r = make_stub().calculate_reward_speedup_penalty(
        {"status": "completed", "compiled": False, "correctness": False, "speedup": 0.0}
    )
    assert r["reward"] == -0.5
    assert r["score"] == -0.5


def test_wrong_but_fast_cannot_be_positive():
    r = make_stub().calculate_reward_speedup_penalty(
        {"status": "completed", "compiled": True, "correctness": False, "speedup": 1.7}
    )
    assert r["reward"] == -0.3
    assert r["score"] == -0.3


def test_correct_slow():
    r = make_stub().calculate_reward_speedup_penalty(
        {"status": "completed", "compiled": True, "correctness": True, "speedup": 0.8}
    )
    assert abs(r["reward"] - 0.9) < 1e-9  # 0.5 + 0.5*0.8


def test_correct_fast_clipped():
    r = make_stub().calculate_reward_speedup_penalty(
        {"status": "completed", "compiled": True, "correctness": True, "speedup": 5.0}
    )
    assert abs(r["reward"] - 2.0) < 1e-9  # 0.5 + 0.5*3.0
    assert r["score"] == r["reward"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
