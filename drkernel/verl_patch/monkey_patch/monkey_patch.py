import inspect
import logging
import os
import time
from functools import wraps
from typing import Callable, List
from unittest.mock import patch

import ray
from verl.single_controller.base import Worker
from verl.single_controller.ray.base import (
    RayClassWithInitArgs,
    _bind_workers_method_to_parent,
    _unwrap_ray_remote,
)


logger = logging.getLogger(__name__)

_VLLM_SHARED_GPU_SLEEP_ASSERTION = "Memory usage increased after sleeping."
_VLLM_SHARED_GPU_SLEEP_PATCH_ENV = "DRKERNEL_VLLM_SHARED_GPU_SLEEP_SAFE"
_VLLM_SLEEP_VERIFY_POLLS_ENV = "DRKERNEL_VLLM_SLEEP_VERIFY_POLLS"
_VLLM_SLEEP_VERIFY_INTERVAL_SECONDS_ENV = (
    "DRKERNEL_VLLM_SLEEP_VERIFY_INTERVAL_SECONDS"
)
_VLLM_WAKEUP_HEADROOM_GIB_ENV = "DRKERNEL_VLLM_WAKEUP_HEADROOM_GIB"
_VLLM_WAKEUP_TIMEOUT_SECONDS_ENV = "DRKERNEL_VLLM_WAKEUP_TIMEOUT_SECONDS"
_VLLM_WAKEUP_POLL_SECONDS_ENV = "DRKERNEL_VLLM_WAKEUP_POLL_SECONDS"
_VLLM_WAKEUP_STABLE_POLLS_ENV = "DRKERNEL_VLLM_WAKEUP_STABLE_POLLS"


def _read_nonnegative_float_env(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw_value!r}") from error
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _read_positive_int_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _required_vllm_wakeup_bytes(allocator, tags: list[str] | None) -> int:
    selected_tags = None if tags is None else set(tags)
    required_bytes = 0
    for data in allocator.pointer_to_data.values():
        if not data.is_asleep:
            continue
        if selected_tags is not None and data.tag not in selected_tags:
            continue
        required_bytes += int(data.handle[1])
    return required_bytes


def _wait_for_vllm_wakeup_memory(
    tags: list[str] | None,
    *,
    allocator=None,
    mem_get_info: Callable | None = None,
    empty_cache: Callable | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> None:
    """Wait before CuMem remapping so a shared-GPU race does not kill the run."""
    if allocator is None:
        from vllm.device_allocator.cumem import CuMemAllocator

        allocator = CuMemAllocator.get_instance()

    if mem_get_info is None or empty_cache is None:
        import torch

        mem_get_info = mem_get_info or torch.cuda.mem_get_info
        empty_cache = empty_cache or torch.cuda.empty_cache

    required_bytes = _required_vllm_wakeup_bytes(allocator, tags)
    if required_bytes == 0:
        return

    gib = 1024**3
    headroom_bytes = int(
        _read_nonnegative_float_env(_VLLM_WAKEUP_HEADROOM_GIB_ENV, 2.0) * gib
    )
    timeout_seconds = _read_nonnegative_float_env(
        _VLLM_WAKEUP_TIMEOUT_SECONDS_ENV, 900.0
    )
    poll_seconds = _read_nonnegative_float_env(_VLLM_WAKEUP_POLL_SECONDS_ENV, 2.0)
    stable_polls_required = _read_positive_int_env(_VLLM_WAKEUP_STABLE_POLLS_ENV, 2)
    admitted_bytes = required_bytes + headroom_bytes

    empty_cache()
    deadline = monotonic_fn() + timeout_seconds
    last_log_at = float("-inf")
    stable_polls = 0

    while True:
        free_bytes, total_bytes = mem_get_info()
        now = monotonic_fn()
        if free_bytes >= admitted_bytes:
            stable_polls += 1
            if stable_polls >= stable_polls_required:
                logger.info(
                    "vLLM wake-up admitted for tags=%s: free=%.2f GiB, "
                    "remap=%.2f GiB, headroom=%.2f GiB, total=%.2f GiB, "
                    "stable_polls=%d",
                    tags,
                    free_bytes / gib,
                    required_bytes / gib,
                    headroom_bytes / gib,
                    total_bytes / gib,
                    stable_polls,
                )
                return
        else:
            stable_polls = 0

        if now >= deadline:
            raise TimeoutError(
                "Timed out waiting for shared-GPU vLLM wake-up admission: "
                f"tags={tags}, free={free_bytes / gib:.2f} GiB, "
                f"remap={required_bytes / gib:.2f} GiB, "
                f"headroom={headroom_bytes / gib:.2f} GiB, "
                f"timeout={timeout_seconds:.1f}s"
            )

        if now - last_log_at >= 30.0:
            logger.warning(
                "Waiting for shared-GPU vLLM wake-up admission for tags=%s: "
                "free=%.2f GiB, required=%.2f GiB (remap=%.2f + "
                "headroom=%.2f), stable=%d/%d",
                tags,
                free_bytes / gib,
                admitted_bytes / gib,
                required_bytes / gib,
                headroom_bytes / gib,
                stable_polls,
                stable_polls_required,
            )
            last_log_at = now
        sleep_fn(poll_seconds)


def _wrap_vllm_wake_up_for_shared_gpu(original_wake_up: Callable) -> Callable:
    @wraps(original_wake_up)
    def shared_gpu_safe_wake_up(self, tags=None):
        _wait_for_vllm_wakeup_memory(tags)
        return original_wake_up(self, tags=tags)

    setattr(shared_gpu_safe_wake_up, "_drkernel_shared_gpu_safe", True)
    setattr(shared_gpu_safe_wake_up, "_drkernel_original_wake_up", original_wake_up)
    return shared_gpu_safe_wake_up


def _poll_vllm_sleep_memory_recovery(
    free_bytes_before_sleep: int,
    *,
    mem_get_info: Callable,
    sleep_fn: Callable[[float], None],
) -> tuple[bool, int | None, int]:
    """Poll device-global free memory after vLLM's sleep assertion."""
    polls = _read_positive_int_env(_VLLM_SLEEP_VERIFY_POLLS_ENV, 5)
    interval_seconds = _read_nonnegative_float_env(
        _VLLM_SLEEP_VERIFY_INTERVAL_SECONDS_ENV, 1.0
    )
    max_free_bytes = None

    for attempt in range(1, polls + 1):
        sleep_fn(interval_seconds)
        try:
            free_bytes_after_sleep = int(mem_get_info()[0])
        except Exception as error:  # Memory telemetry must not kill the worker.
            logger.warning(
                "Unable to recheck device memory after vLLM sleep assertion: %s",
                error,
            )
            return False, max_free_bytes, attempt

        max_free_bytes = max(
            free_bytes_after_sleep,
            max_free_bytes if max_free_bytes is not None else free_bytes_after_sleep,
        )
        if free_bytes_after_sleep >= free_bytes_before_sleep:
            return True, max_free_bytes, attempt

    return False, max_free_bytes, polls


def _wrap_vllm_sleep_for_shared_gpu(
    original_sleep: Callable,
    *,
    mem_get_info: Callable | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable:
    """Ignore only vLLM's global-memory accounting false positive."""

    if mem_get_info is None:
        import torch

        mem_get_info = torch.accelerator.get_memory_info

    @wraps(original_sleep)
    def shared_gpu_safe_sleep(self, *args, **kwargs):
        try:
            free_bytes_before_sleep = int(mem_get_info()[0])
        except Exception as error:  # The original vLLM sleep remains authoritative.
            logger.warning("Unable to sample memory before vLLM sleep: %s", error)
            free_bytes_before_sleep = None

        try:
            return original_sleep(self, *args, **kwargs)
        except AssertionError as error:
            if str(error) != _VLLM_SHARED_GPU_SLEEP_ASSERTION:
                raise

            recovered = False
            max_free_bytes = None
            attempts = 0
            if free_bytes_before_sleep is not None:
                recovered, max_free_bytes, attempts = (
                    _poll_vllm_sleep_memory_recovery(
                        free_bytes_before_sleep,
                        mem_get_info=mem_get_info,
                        sleep_fn=sleep_fn,
                    )
                )

            gib = 1024**3
            if recovered:
                logger.warning(
                    "vLLM sleep memory-accounting assertion recovered after "
                    "%d verification poll(s); continuing.",
                    attempts,
                )
                return None

            before_gib = (
                "unknown"
                if free_bytes_before_sleep is None
                else f"{free_bytes_before_sleep / gib:.2f} GiB"
            )
            max_after_gib = (
                "unknown"
                if max_free_bytes is None
                else f"{max_free_bytes / gib:.2f} GiB"
            )
            logger.warning(
                "vLLM sleep memory-accounting assertion did not recover after "
                "%d verification poll(s) (free before=%s, max observed=%s). "
                "Continuing because %s=1 and device-global free memory cannot "
                "attribute concurrent allocations to this worker. The sleep "
                "backend completed successfully.",
                attempts,
                before_gib,
                max_after_gib,
                _VLLM_SHARED_GPU_SLEEP_PATCH_ENV,
            )
            return None

    setattr(shared_gpu_safe_sleep, "_drkernel_shared_gpu_safe", True)
    setattr(shared_gpu_safe_sleep, "_drkernel_original_sleep", original_sleep)
    return shared_gpu_safe_sleep


def apply_vllm_shared_gpu_sleep_patch() -> bool:
    """Patch vLLM sleep accounting and wake-up admission on shared GPUs."""
    if os.environ.get(_VLLM_SHARED_GPU_SLEEP_PATCH_ENV) != "1":
        return False

    from vllm.v1.worker.gpu_worker import Worker as VLLMGPUWorker

    patched = False
    if not getattr(VLLMGPUWorker.sleep, "_drkernel_shared_gpu_safe", False):
        VLLMGPUWorker.sleep = _wrap_vllm_sleep_for_shared_gpu(VLLMGPUWorker.sleep)
        patched = True
    if not getattr(VLLMGPUWorker.wake_up, "_drkernel_shared_gpu_safe", False):
        VLLMGPUWorker.wake_up = _wrap_vllm_wake_up_for_shared_gpu(
            VLLMGPUWorker.wake_up
        )
        patched = True
    return patched


def _get_base_class(mros: List):
    for cls in mros[0]:
        if cls.__name__ == 'Worker':
            return cls
    raise ValueError('Cannot support other base class')


def create_colocated_worker_cls_patch(class_dict: dict[str, RayClassWithInitArgs]):
    """
    This function should return a class instance that delegates the calls to every
    cls in cls_dict
    """
    cls_dict = {}
    init_args_dict = {}
    worker_cls = _get_base_class([inspect.getmro(cls.cls.__ray_actor_class__) for cls in class_dict.values()])

    assert issubclass(worker_cls, Worker), f"worker_cls {worker_cls} should be a subclass of Worker"

    for key, cls in class_dict.items():
        cls_dict[key] = cls.cls
        init_args_dict[key] = {'args': cls.args, 'kwargs': cls.kwargs}

    assert cls_dict.keys() == init_args_dict.keys()

    # TODO: create a class with customizable name
    class WorkerDict(worker_cls):

        def __init__(self):
            super().__init__()
            self.worker_dict = {}
            for key, user_defined_cls in cls_dict.items():
                user_defined_cls = _unwrap_ray_remote(user_defined_cls)
                # directly instantiate the class without remote
                # in worker class, e.g. <verl.single_controller.base.worker.Worker> when DISABLE_WORKER_INIT == 1 it will return immediately
                with patch.dict(os.environ, {'DISABLE_WORKER_INIT': '1'}):
                    self.worker_dict[key] = user_defined_cls(
                        *init_args_dict[key].get('args', ()), **init_args_dict[key].get('kwargs', {})
                    )

    # now monkey-patch the methods from inner class to WorkerDict
    for key, user_defined_cls in cls_dict.items():
        user_defined_cls = _unwrap_ray_remote(user_defined_cls)
        _bind_workers_method_to_parent(WorkerDict, key, user_defined_cls)

    remote_cls = ray.remote(WorkerDict)
    remote_cls = RayClassWithInitArgs(cls=remote_cls)
    return remote_cls


def _apply_create_colocated_worker_cls_patch():
    import verl.single_controller.ray.base

    verl.single_controller.ray.base.create_colocated_worker_cls = create_colocated_worker_cls_patch


def apply_single_controller_patches(use_new=True):
    if use_new:
        _apply_create_colocated_worker_cls_patch()
