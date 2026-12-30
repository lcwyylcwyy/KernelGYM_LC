"""KernelBench timing helpers (toolkit layer)."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

from kernelgym.toolkit.kernelbench.profiling import (
    extract_profiling_metrics,
    profiling_context,
)


def time_execution_with_cuda_event(
    kernel_fn: callable,
    *args,
    num_warmup: int = 3,
    num_trials: int = 10,
    verbose: bool = True,
    device: torch.device = None,
    enable_profiling: bool = False,
    inputs_factory: Callable[[], tuple[Any, ...] | list[Any]] | None = None,
) -> Tuple[List[float], Dict[str, Any]]:
    if device is None:
        if verbose:
            print(f"Using current device: {torch.cuda.current_device()}")
        device = torch.cuda.current_device()

    def _call_args() -> tuple[Any, ...]:
        if inputs_factory is None:
            return args
        fresh_args = inputs_factory()
        if isinstance(fresh_args, tuple):
            return fresh_args
        if isinstance(fresh_args, list):
            return tuple(fresh_args)
        return (fresh_args,)

    for _ in range(num_warmup):
        current_args = _call_args()
        if inputs_factory is not None:
            torch.cuda.synchronize(device=device)
        kernel_fn(*current_args)
        torch.cuda.synchronize(device=device)

    print(
        f"[Profiling] Using device: {device} {torch.cuda.get_device_name(device)}, warm up {num_warmup}, trials {num_trials}"
    )
    elapsed_times = []

    for trial in range(num_trials):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        current_args = _call_args()
        if inputs_factory is not None:
            torch.cuda.synchronize(device=device)

        start_event.record()
        kernel_fn(*current_args)
        end_event.record()

        torch.cuda.synchronize(device=device)

        elapsed_time_ms = start_event.elapsed_time(end_event)
        if verbose:
            print(f"Trial {trial + 1}: {elapsed_time_ms:.3g} ms")
        elapsed_times.append(elapsed_time_ms)

    profiling_metrics: Dict[str, Any] = {}
    if enable_profiling:
        try:
            torch.cuda.synchronize(device=device)

            num_profiling_trials = min(10, num_trials)
            print(
                f"[Profiling] Running {num_profiling_trials} additional iterations for profiling..."
            )

            with profiling_context(True) as prof:
                for _ in range(num_profiling_trials):
                    current_args = _call_args()
                    if inputs_factory is not None:
                        torch.cuda.synchronize(device=device)
                    kernel_fn(*current_args)
                torch.cuda.synchronize(device=device)

            profiling_metrics = extract_profiling_metrics(prof)
            if profiling_metrics:
                print(
                    f"[Profiling] Captured {profiling_metrics.get('kernel_count', 0)} CUDA kernels"
                )
                print(
                    f"[Profiling] Total CUDA time: {profiling_metrics.get('total_cuda_time_us', 0):.2f} us"
                )

        except Exception as e:
            print(f"[Profiling] Warning: Profiling failed: {e}")
            profiling_metrics = {"profiling_error": str(e)}

    return elapsed_times, profiling_metrics


def run_profiling_only(
    kernel_fn: callable,
    *args,
    num_trials: int = 10,
    verbose: bool = True,
    device: torch.device = None,
) -> Dict[str, Any]:
    if device is None:
        if verbose:
            print(f"Using current device: {torch.cuda.current_device()}")
        device = torch.cuda.current_device()

    profiling_metrics: Dict[str, Any] = {}
    try:
        torch.cuda.synchronize(device=device)
        print(f"[Profiling] Running {num_trials} iterations (profiling-only)...")
        with profiling_context(True) as prof:
            for _ in range(num_trials):
                kernel_fn(*args)
            torch.cuda.synchronize(device=device)
        profiling_metrics = extract_profiling_metrics(prof)
        if profiling_metrics:
            print(
                f"[Profiling] Captured {profiling_metrics.get('kernel_count', 0)} CUDA kernels"
            )
    except Exception as e:
        print(f"[Profiling] Warning: Profiling-only failed: {e}")
        profiling_metrics = {"profiling_error": str(e)}

    return profiling_metrics


def get_timing_stats(elapsed_times: List[float], device: torch.device = None) -> dict:
    stats = {
        "mean": float(f"{np.mean(elapsed_times):.3g}"),
        # 5 significant digits: the speedup bonus has a 1.05x dead band; 3 digits adds ~0.5% rounding noise
        "median": float(f"{np.median(elapsed_times):.5g}"),
        "std": float(f"{np.std(elapsed_times):.3g}"),
        "min": float(f"{np.min(elapsed_times):.3g}"),
        "max": float(f"{np.max(elapsed_times):.3g}"),
        "num_trials": len(elapsed_times),
    }

    if device:
        stats["hardware"] = torch.cuda.get_device_name(device=device)
        stats["device"] = str(device)

    return stats


def pick_runtime(stats: Dict[str, Any]) -> float:
    """Runtime used for speedup: KERNELGYM_TIMING_STAT=mean (default, unchanged) or median.

    The median is robust to the occasional slow trial (clock change, a competing process on the
    host), which matters for a 1.05x dead band measured on a MIG slice.
    """
    name = os.environ.get("KERNELGYM_TIMING_STAT", "mean").strip().lower()
    if name not in ("mean", "median"):
        name = "mean"
    return stats.get(name, stats["mean"])
