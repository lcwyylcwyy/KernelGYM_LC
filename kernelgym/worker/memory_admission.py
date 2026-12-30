"""Host-memory admission control for concurrent KernelGym evaluations."""

from __future__ import annotations

import ast
import fcntl
import logging
import math
import os
import textwrap
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple


logger = logging.getLogger("kernelgym.memory_admission")

GIB = 1024**3

_DTYPE_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float16": 2,
    "half": 2,
    "bfloat16": 2,
    "int16": 2,
    "short": 2,
    "float32": 4,
    "float": 4,
    "int32": 4,
    "int": 4,
    "complex64": 8,
    "float64": 8,
    "double": 8,
    "int64": 8,
    "long": 8,
    "complex128": 16,
}

_SHAPE_CONSTRUCTORS = {
    "empty",
    "empty_strided",
    "full",
    "ones",
    "rand",
    "randn",
    "zeros",
}

_DEFAULT_DTYPE_BYTES = {
    "arange": 8,
    "randint": 8,
    "randperm": 8,
}

_ALLOCATING_METHODS = {
    "clone",
    "contiguous",
    "expand",
    "repeat",
    "repeat_interleave",
    "tile",
    "to",
}


@dataclass(frozen=True)
class InputMemoryEstimate:
    bytes: int
    complete: bool
    allocation_count: int
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AdmissionDecision:
    task_id: str
    estimated_bytes: int
    estimate_complete: bool
    slots: int
    total_slots: int
    wait_seconds: float
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class AdmissionConfig:
    enabled: bool
    total_slots: int
    lock_dir: Path
    poll_seconds: float
    wait_log_seconds: float

    @classmethod
    def from_environment(cls) -> "AdmissionConfig":
        return cls(
            enabled=_env_bool("KERNELGYM_MEMORY_ADMISSION_ENABLED", False),
            total_slots=max(
                1, int(os.getenv("KERNELGYM_MEMORY_ADMISSION_SLOTS", "8"))
            ),
            lock_dir=Path(
                os.getenv(
                    "KERNELGYM_MEMORY_ADMISSION_LOCK_DIR",
                    "/tmp/kernelgym_memory_admission",
                )
            ),
            poll_seconds=max(
                0.01,
                float(os.getenv("KERNELGYM_MEMORY_ADMISSION_POLL_SECONDS", "0.1")),
            ),
            wait_log_seconds=max(
                1.0,
                float(
                    os.getenv(
                        "KERNELGYM_MEMORY_ADMISSION_WAIT_LOG_SECONDS", "30"
                    )
                ),
            ),
        )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _attribute_name(node: ast.AST) -> Optional[str]:
    parts: List[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def _safe_value(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, (ast.Tuple, ast.List)):
        values = [_safe_value(item, env) for item in node.elts]
        return None if any(value is None for value in values) else values
    if isinstance(node, ast.UnaryOp):
        value = _safe_value(node.operand, env)
        if not isinstance(value, (int, float)):
            return None
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        return None
    if isinstance(node, ast.BinOp):
        left = _safe_value(node.left, env)
        right = _safe_value(node.right, env)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                return left**right
        except (ArithmeticError, OverflowError):
            return None
    if isinstance(node, ast.Call):
        name = _attribute_name(node.func)
        if name in {"int", "float"} and len(node.args) == 1:
            value = _safe_value(node.args[0], env)
            if isinstance(value, (int, float)):
                return int(value) if name == "int" else float(value)
    return None


def _assign_value(target: ast.AST, value: Any, env: Dict[str, Any]) -> None:
    if isinstance(target, ast.Name):
        if value is not None:
            env[target.id] = value
        return
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, Sequence):
        if len(target.elts) == len(value):
            for item, item_value in zip(target.elts, value):
                _assign_value(item, item_value, env)


def _dtype_bytes(call: ast.Call, constructor: str) -> Optional[int]:
    for keyword in call.keywords:
        if keyword.arg != "dtype":
            continue
        dtype_name = _attribute_name(keyword.value)
        if dtype_name:
            return _DTYPE_BYTES.get(dtype_name.rsplit(".", 1)[-1])
        return None
    return _DEFAULT_DTYPE_BYTES.get(constructor, 4)


def _shape_product(value: Any) -> Optional[int]:
    if isinstance(value, (int, float)):
        dimensions = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        dimensions = list(value)
    else:
        return None
    product = 1
    for dimension in dimensions:
        if not isinstance(dimension, (int, float)) or int(dimension) != dimension:
            return None
        dimension = int(dimension)
        if dimension < 0:
            return None
        product *= dimension
    return product


def _shape_from_call(
    call: ast.Call, constructor: str, env: Mapping[str, Any]
) -> Optional[int]:
    if constructor == "randint":
        size_node = None
        for keyword in call.keywords:
            if keyword.arg in {"size", "shape"}:
                size_node = keyword.value
                break
        if size_node is None and len(call.args) >= 3:
            size_node = call.args[2]
        if size_node is None and len(call.args) >= 2:
            size_node = call.args[1]
        return _shape_product(_safe_value(size_node, env)) if size_node else None

    if constructor in {"arange", "linspace", "logspace"}:
        values = [_safe_value(arg, env) for arg in call.args[:3]]
        if constructor in {"linspace", "logspace"}:
            steps = values[2] if len(values) >= 3 else 100
            return int(steps) if isinstance(steps, (int, float)) and steps >= 0 else None
        if not values or values[0] is None:
            return None
        start, stop, step = (0, values[0], 1)
        if len(values) >= 2:
            start, stop = values[0], values[1]
        if len(values) >= 3:
            step = values[2]
        if not all(isinstance(value, (int, float)) for value in (start, stop, step)):
            return None
        if step == 0:
            return None
        return max(0, int(math.ceil((stop - start) / step)))

    if constructor == "randperm":
        if not call.args:
            return None
        value = _safe_value(call.args[0], env)
        return int(value) if isinstance(value, (int, float)) and value >= 0 else None

    if constructor == "eye":
        if not call.args:
            return None
        rows = _safe_value(call.args[0], env)
        cols = _safe_value(call.args[1], env) if len(call.args) > 1 else rows
        if not isinstance(rows, (int, float)) or not isinstance(cols, (int, float)):
            return None
        return int(rows) * int(cols)

    if constructor in {"tensor", "as_tensor"}:
        if not call.args:
            return None
        value = _safe_value(call.args[0], env)

        def count_items(item: Any) -> int:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                return sum(count_items(child) for child in item)
            return 1

        return count_items(value) if value is not None else None

    if constructor in _SHAPE_CONSTRUCTORS:
        if not call.args:
            return None
        shape_node = call.args[0]
        shape_value = _safe_value(shape_node, env)
        if not isinstance(shape_value, Sequence) or isinstance(shape_value, (str, bytes)):
            positional = []
            for arg in call.args:
                value = _safe_value(arg, env)
                if not isinstance(value, (int, float)):
                    break
                positional.append(value)
            if positional:
                shape_value = positional
        return _shape_product(shape_value)

    return None


class _InputFunctionEstimator(ast.NodeVisitor):
    def __init__(self, initial_env: Mapping[str, Any]):
        self.env = dict(initial_env)
        self.total_bytes = 0
        self.allocation_count = 0
        self.complete = True
        self.reasons: List[str] = []

    def _mark_unknown(self, reason: str) -> None:
        self.complete = False
        if reason not in self.reasons:
            self.reasons.append(reason)

    def visit_Assign(self, node: ast.Assign) -> None:
        # Dispatch on the RHS itself: generic_visit would skip a root Call.
        self.visit(node.value)
        value = _safe_value(node.value, self.env)
        for target in node.targets:
            _assign_value(target, value, self.env)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            _assign_value(node.target, _safe_value(node.value, self.env), self.env)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.generic_visit(node)
        self._mark_unknown("augmented assignment in input builder")

    def visit_For(self, node: ast.For) -> None:
        self._mark_unknown("loop in input builder")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self._mark_unknown("loop in input builder")
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._mark_unknown("comprehension in input builder")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _attribute_name(node.func)
        if name:
            parts = name.split(".")
            constructor = parts[-1]
            if name.startswith("torch."):
                supported = (
                    constructor in _SHAPE_CONSTRUCTORS
                    or constructor
                    in {
                        "arange",
                        "as_tensor",
                        "eye",
                        "linspace",
                        "logspace",
                        "randint",
                        "randperm",
                        "tensor",
                    }
                )
                if supported:
                    elements = _shape_from_call(node, constructor, self.env)
                    item_bytes = _dtype_bytes(node, constructor)
                    if elements is None or item_bytes is None:
                        self._mark_unknown(f"unresolved torch.{constructor} allocation")
                    else:
                        self.total_bytes += elements * item_bytes
                        self.allocation_count += 1
                elif constructor not in {
                    "device",
                    "manual_seed",
                    "set_default_dtype",
                }:
                    self._mark_unknown(f"unsupported torch.{constructor} call")
            elif constructor in _ALLOCATING_METHODS:
                self._mark_unknown(f"unsupported .{constructor} allocation")
        self.generic_visit(node)


def estimate_reference_input_memory(reference_code: str) -> InputMemoryEstimate:
    try:
        tree = ast.parse(textwrap.dedent(reference_code).lstrip())
    except (SyntaxError, TypeError) as error:
        return InputMemoryEstimate(0, False, 0, (f"AST parse failed: {error}",))

    module_env: Dict[str, Any] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            value = _safe_value(statement.value, module_env)
            for target in statement.targets:
                _assign_value(target, value, module_env)
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            _assign_value(
                statement.target,
                _safe_value(statement.value, module_env),
                module_env,
            )

    builders = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"get_init_inputs", "get_inputs"}
    ]
    if not builders:
        return InputMemoryEstimate(0, False, 0, ("input builder not found",))

    total_bytes = 0
    allocation_count = 0
    complete = True
    reasons: List[str] = []
    for builder in builders:
        estimator = _InputFunctionEstimator(module_env)
        for statement in builder.body:
            estimator.visit(statement)
        total_bytes += estimator.total_bytes
        allocation_count += estimator.allocation_count
        complete = complete and estimator.complete
        reasons.extend(reason for reason in estimator.reasons if reason not in reasons)

    return InputMemoryEstimate(
        total_bytes,
        complete,
        allocation_count,
        tuple(reasons),
    )


def slots_for_estimate(
    estimate: InputMemoryEstimate, total_slots: int = 8
) -> int:
    if not estimate.complete:
        return total_slots
    large_above_gib = os.getenv("KERNELGYM_MEMORY_ADMISSION_LARGE_ABOVE_GIB")
    if large_above_gib is not None:
        threshold = float(large_above_gib)
        large_concurrency = int(os.getenv("KERNELGYM_MEMORY_ADMISSION_LARGE_CONCURRENCY", "2"))
        budget = float(os.environ["KERNELGYM_MEMORY_ADMISSION_GPU_BUDGET_GIB"])
        factor = float(os.getenv("KERNELGYM_MEMORY_ADMISSION_INPUT_FACTOR", "2"))
        if min(threshold, large_concurrency, budget, factor) <= 0:
            raise ValueError("Admission threshold, concurrency, budget and input factor must be positive")
        # Input allocation is not a peak bound; this is a conservative reservation heuristic.
        reservation_gib = factor * estimate.bytes / GIB + 1.0
        weighted_slots = min(total_slots, max(1, math.ceil(reservation_gib / budget * total_slots)))
        large_slots = math.ceil(total_slots / large_concurrency) if estimate.bytes > threshold * GIB else 1
        return max(weighted_slots, large_slots)
    serial_above_gib = os.getenv("KERNELGYM_MEMORY_ADMISSION_SERIAL_ABOVE_GIB")
    if serial_above_gib is not None:
        threshold_gib = float(serial_above_gib)
        if threshold_gib <= 0:
            raise ValueError(
                "KERNELGYM_MEMORY_ADMISSION_SERIAL_ABOVE_GIB must be positive"
            )
        return total_slots if estimate.bytes > threshold_gib * GIB else 1
    if estimate.bytes >= 16 * GIB:
        return total_slots
    if estimate.bytes >= 8 * GIB:
        return max(1, math.ceil(total_slots / 2))
    if estimate.bytes >= 4 * GIB:
        return max(1, math.ceil(total_slots / 4))
    return 1


class _SlotLease:
    def __init__(self, handles: Sequence[Any]):
        self._handles = list(handles)

    def release(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()


def _try_acquire_slots(
    lock_dir: Path, required_slots: int, total_slots: int
) -> Optional[_SlotLease]:
    lock_dir.mkdir(parents=True, exist_ok=True)
    coordinator = (lock_dir / "coordinator.lock").open("a+")
    handles: List[Any] = []
    try:
        fcntl.flock(coordinator.fileno(), fcntl.LOCK_EX)
        for index in range(total_slots):
            handle = (lock_dir / f"slot-{index}.lock").open("a+")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            handles.append(handle)
            if len(handles) == required_slots:
                return _SlotLease(handles)
        _SlotLease(handles).release()
        return None
    finally:
        fcntl.flock(coordinator.fileno(), fcntl.LOCK_UN)
        coordinator.close()


def _try_acquire_turnstile(lock_dir: Path, exclusive: bool) -> Optional[Any]:
    lock_dir.mkdir(parents=True, exist_ok=True)
    handle = (lock_dir / "reservation.lock").open("a+")
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _release_lock(handle: Any) -> None:
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def _gpu_headroom_available(estimate: InputMemoryEstimate, device: str) -> bool:
    if not _env_bool("KERNELGYM_MEMORY_ADMISSION_CHECK_GPU_FREE", False):
        return True
    import torch
    budget = float(os.environ["KERNELGYM_MEMORY_ADMISSION_GPU_BUDGET_GIB"])
    factor = float(os.getenv("KERNELGYM_MEMORY_ADMISSION_INPUT_FACTOR", "2"))
    headroom = float(os.getenv("KERNELGYM_MEMORY_ADMISSION_GPU_HEADROOM_GIB", "8"))
    reserve = min(budget, factor * estimate.bytes / GIB + 1.0) if estimate.complete else budget
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return free_bytes >= (reserve + headroom) * GIB


@contextmanager
def memory_admission(
    task_data: Mapping[str, Any],
    config: Optional[AdmissionConfig] = None,
) -> Iterator[AdmissionDecision]:
    config = config or AdmissionConfig.from_environment()
    task_id = str(task_data.get("task_id", "unknown"))
    reference_code = task_data.get("reference_code")
    estimate = estimate_reference_input_memory(reference_code or "")
    required_slots = slots_for_estimate(estimate, config.total_slots)

    if not config.enabled:
        yield AdmissionDecision(
            task_id,
            estimate.bytes,
            estimate.complete,
            0,
            config.total_slots,
            0.0,
            estimate.reasons,
        )
        return

    started = time.monotonic()
    next_log = config.wait_log_seconds
    lease = None
    turnstile = None
    needs_reservation = required_slots > 1
    device = str(task_data.get("device", "cuda:0"))
    try:
        while lease is None:
            if turnstile is None:
                turnstile = _try_acquire_turnstile(
                    config.lock_dir, exclusive=needs_reservation
                )
            if turnstile is not None:
                has_headroom = _gpu_headroom_available(estimate, device)
                if has_headroom:
                    lease = _try_acquire_slots(
                        config.lock_dir, required_slots, config.total_slots
                    )
                release_turnstile = lease is not None or not needs_reservation
                if not has_headroom and needs_reservation:
                    # Let admitted work drain, but do not block smaller tasks
                    # when freeing every admission slot cannot make us fit.
                    idle_slots = _try_acquire_slots(
                        config.lock_dir, config.total_slots, config.total_slots
                    )
                    if idle_slots is not None:
                        idle_slots.release()
                        release_turnstile = True
                if release_turnstile:
                    _release_lock(turnstile)
                    turnstile = None
            waited = time.monotonic() - started
            if lease is None:
                if waited >= next_log:
                    logger.warning(
                        "Memory admission waiting: task=%s estimate_gib=%.2f "
                        "complete=%s slots=%d/%d waited=%.1fs reasons=%s",
                        task_id,
                        estimate.bytes / GIB,
                        estimate.complete,
                        required_slots,
                        config.total_slots,
                        waited,
                        estimate.reasons,
                    )
                    next_log += config.wait_log_seconds
                time.sleep(config.poll_seconds)
    except BaseException:
        if turnstile is not None:
            _release_lock(turnstile)
        raise

    wait_seconds = time.monotonic() - started
    decision = AdmissionDecision(
        task_id,
        estimate.bytes,
        estimate.complete,
        required_slots,
        config.total_slots,
        wait_seconds,
        estimate.reasons,
    )
    logger.info(
        "Memory admission acquired: task=%s estimate_gib=%.2f complete=%s "
        "slots=%d/%d waited=%.3fs reasons=%s",
        task_id,
        estimate.bytes / GIB,
        estimate.complete,
        required_slots,
        config.total_slots,
        wait_seconds,
        estimate.reasons,
    )
    try:
        yield decision
    finally:
        lease.release()
        logger.info(
            "Memory admission released: task=%s slots=%d/%d",
            task_id,
            required_slots,
            config.total_slots,
        )
