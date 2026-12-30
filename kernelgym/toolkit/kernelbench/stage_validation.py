"""Online semantic-stage tracing for KernelBench correctness diagnostics.

The mechanism defaults to shadow mode. It traces material reference ATen
operations on fresh inputs, samples non-input tensors visible at Triton launch
boundaries, and aligns observations by contract and sampled values. Explicit
active mode can expose only bounded scalar progress to the reward path; raw
sample values never leave this module.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import os
import random
import secrets
import tempfile
import threading
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from kernelgym.toolkit.kernelbench import triton_detect as detect
from kernelgym.toolkit.kernelbench.correctness import (
    output_structure_error,
    output_value_mismatch,
)


STAGE_VALIDATION_SCHEMA_VERSION = 1
STAGE_REFERENCE_CACHE_SCHEMA_VERSION = 2
_TRITON_PATCH_LOCK = threading.RLock()


def _reference_cache_digest(
    reference_cache_key: str,
    *,
    seed: int,
    sample_count: int,
    max_stages: int,
) -> str:
    payload = (
        f"cache_schema={STAGE_REFERENCE_CACHE_SCHEMA_VERSION}|"
        f"stage_schema={STAGE_VALIDATION_SCHEMA_VERSION}|"
        f"reference={reference_cache_key}|seed={int(seed)}|"
        f"sample_count={int(sample_count)}|max_stages={int(max_stages)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_reference_cache(path: str, expected_digest: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    try:
        try:
            artifact = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            artifact = torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(artifact, dict):
        return None
    if artifact.get("cache_schema_version") != STAGE_REFERENCE_CACHE_SCHEMA_VERSION:
        return None
    if artifact.get("cache_digest") != expected_digest:
        return None
    if not isinstance(artifact.get("stage_spec"), dict):
        return None
    if not isinstance(artifact.get("live_stages"), list):
        return None
    return artifact


def _store_reference_cache(path: str, artifact: dict[str, Any]) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix="stage-ref-", suffix=".pt", dir=directory
    )
    os.close(fd)
    try:
        torch.save(artifact, temporary_path)
        os.replace(temporary_path, path)
    finally:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass


def _iter_tensor_paths(
    value: Any, path: str = "value"
) -> Iterable[tuple[str, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, tuple):
        for index, item in enumerate(value):
            yield from _iter_tensor_paths(item, f"{path}[{index}]")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _iter_tensor_paths(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_tensor_paths(item, f"{path}[{key!r}]")


def _storage_ptr(tensor: torch.Tensor) -> int | None:
    try:
        pointer = int(tensor.untyped_storage().data_ptr())
    except Exception:  # noqa: BLE001
        return None
    return pointer or None


def _storage_ptrs(value: Any) -> set[int]:
    return {
        pointer
        for _path, tensor in _iter_tensor_paths(value)
        if (pointer := _storage_ptr(tensor)) is not None
    }


def _clone_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone_value(item) for item in value)
    if isinstance(value, list):
        return [_clone_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone_value(item) for key, item in value.items()}
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001
        return value


def _snapshot_module_buffers(
    model: torch.nn.Module,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(buffer, buffer.detach().clone()) for buffer in model.buffers()]


def _restore_module_buffers(snapshot: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    with torch.no_grad():
        for buffer, saved in snapshot:
            buffer.copy_(saved)


def _set_replay_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sample_indices(numel: int, sample_count: int, seed: int) -> tuple[int, ...]:
    if numel <= 0 or sample_count <= 0:
        return ()
    count = min(numel, sample_count)
    if count == numel:
        return tuple(range(numel))

    mixed_seed = (
        int(seed)
        ^ (int(numel) * 0x9E3779B185EBCA87)
        ^ (int(sample_count) * 0xC2B2AE3D27D4EB4F)
    ) & ((1 << 64) - 1)
    rng = random.Random(mixed_seed)
    selected = {0, numel - 1}
    while len(selected) < count:
        selected.add(rng.randrange(numel))
    return tuple(sorted(selected))


def _normalise_sample(values: torch.Tensor) -> torch.Tensor:
    if values.is_complex():
        return values.to(torch.complex128)
    if values.is_floating_point():
        return values.to(torch.float64)
    return values.to(torch.int64)


def _sample_summary(values: torch.Tensor) -> dict[str, Any]:
    normalised = _normalise_sample(values)
    if normalised.numel() == 0:
        return {"finite_ratio": 1.0, "mean": None, "min": None, "max": None}

    metric_values = normalised.abs() if normalised.is_complex() else normalised
    metric_values = metric_values.to(torch.float64)
    finite = torch.isfinite(metric_values)
    finite_values = metric_values[finite]
    if finite_values.numel() == 0:
        return {"finite_ratio": 0.0, "mean": None, "min": None, "max": None}
    return {
        "finite_ratio": float(finite.to(torch.float64).mean().item()),
        "mean": float(finite_values.mean().item()),
        "min": float(finite_values.min().item()),
        "max": float(finite_values.max().item()),
    }


def _tensor_probe(
    tensor: torch.Tensor,
    *,
    seed: int,
    sample_count: int,
) -> dict[str, Any]:
    probe: dict[str, Any] = {
        "shape": [int(size) for size in tensor.shape],
        "stride": [int(stride) for stride in tensor.stride()],
        "dtype": str(tensor.dtype),
        "device_type": tensor.device.type,
        "numel": int(tensor.numel()),
        "output_bytes": int(tensor.numel() * tensor.element_size()),
        "sample_supported": False,
        "_storage_ptr": _storage_ptr(tensor),
    }
    if tensor.layout != torch.strided:
        probe["sample_error"] = f"unsupported_layout:{tensor.layout}"
        return probe

    indices = _sample_indices(tensor.numel(), sample_count, seed)
    try:
        if indices:
            index_tensor = torch.tensor(indices, device=tensor.device, dtype=torch.long)
            sampled = torch.take(tensor.detach(), index_tensor).cpu()
        else:
            sampled = torch.empty(0, dtype=tensor.dtype)
        normalised = _normalise_sample(sampled).contiguous()
        digest = hashlib.sha256()
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(indices).encode("utf-8"))
        digest.update(normalised.numpy().tobytes())
        probe.update(
            {
                "sample_supported": True,
                "sample_count": len(indices),
                "sample_digest": digest.hexdigest(),
                "sample_summary": _sample_summary(sampled),
                "_sample_indices": indices,
                "_sample_values": normalised,
            }
        )
    except Exception as error:  # noqa: BLE001
        probe["sample_error"] = f"{type(error).__name__}: {error}"
    return probe


def _public_probe(probe: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in probe.items() if not key.startswith("_")}


def _material_tensor_outputs(
    name: str,
    inputs: Any,
    output: Any,
) -> list[tuple[str, torch.Tensor]]:
    outputs = list(_iter_tensor_paths(output, "output"))
    if not outputs:
        return []
    input_ptrs = _storage_ptrs(inputs)
    output_ptrs = _storage_ptrs(output)
    reuses_input_storage = bool(output_ptrs) and output_ptrs.issubset(input_ptrs)
    material = name not in detect._NON_MATERIAL_ATEN_OPS and not (
        name in detect._ALIAS_ONLY_WHEN_STORAGE_REUSED_ATEN_OPS and reuses_input_storage
    )
    return outputs if material else []


def _credit_neutral(name: str, args: tuple, kwargs: dict, output: Any) -> bool:
    """Identify value-preserving boundaries, not arbitrary ATen fallbacks."""
    if name in {
        "aten::dropout", "aten::dropout_", "aten::feature_dropout", "aten::feature_dropout_",
        "aten::alpha_dropout", "aten::alpha_dropout_",
        "aten::feature_alpha_dropout", "aten::feature_alpha_dropout_",
    }:
        train = args[2] if len(args) > 2 else kwargs.get("train")
        p = args[1] if len(args) > 1 else kwargs.get("p")
        return train is False or p == 0
    if name in {"aten::to", "aten::_to_copy"}:
        src = args[0] if args else kwargs.get("self")
        return (
            isinstance(src, torch.Tensor) and isinstance(output, torch.Tensor)
            and src.dtype == output.dtype and src.device == output.device
            and src.layout == output.layout and src.shape == output.shape
        )
    return name in {
        "aten::detach_", "aten::clone", "aten::contiguous", "aten::expand",
        "aten::expand_as", "aten::broadcast_to", "aten::broadcast_tensors",
    }


class _ReferenceStageTrace(TorchDispatchMode):
    def __init__(self, *, seed: int, sample_count: int, max_stages: int):
        super().__init__()
        self.seed = int(seed)
        self.sample_count = int(sample_count)
        self.max_stages = int(max_stages)
        self.stages: list[dict[str, Any]] = []
        self._producer_by_storage: dict[int, str] = {}
        self.material_stage_count = 0
        self.truncated = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        dependency_output_ids = sorted(
            {
                self._producer_by_storage[pointer]
                for pointer in _storage_ptrs((args, kwargs))
                if pointer in self._producer_by_storage
            }
        )
        output = func(*args, **kwargs)
        schema = getattr(func, "_schema", None)
        name = str(getattr(schema, "name", None) or func)
        tensor_outputs = _material_tensor_outputs(name, (args, kwargs), output)
        if not tensor_outputs:
            return output

        self.material_stage_count += 1
        if len(self.stages) >= self.max_stages:
            self.truncated = True
            return output

        stage_id = f"stage_{self.material_stage_count:04d}"
        stage_outputs = []
        for output_index, (path, tensor) in enumerate(tensor_outputs):
            output_id = f"{stage_id}.out{output_index}"
            probe = _tensor_probe(
                tensor,
                seed=self.seed,
                sample_count=self.sample_count,
            )
            stage_outputs.append(
                {
                    "id": output_id,
                    "path": path,
                    "live": False,
                    "is_final_output": False,
                    "probe": probe,
                }
            )
            pointer = probe.get("_storage_ptr")
            if pointer is not None:
                self._producer_by_storage[pointer] = output_id

        self.stages.append(
            {
                "id": stage_id,
                "ordinal": self.material_stage_count,
                "op": name,
                "credit_neutral": _credit_neutral(name, args, kwargs, output),
                "dependency_output_ids": dependency_output_ids,
                "outputs": stage_outputs,
            }
        )
        return output

    def build_spec(
        self, final_output: Any
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        final_output_ids = {
            self._producer_by_storage[pointer]
            for pointer in _storage_ptrs(final_output)
            if pointer in self._producer_by_storage
        }
        stage_by_output = {
            output["id"]: stage for stage in self.stages for output in stage["outputs"]
        }
        live_output_ids = set(final_output_ids)
        pending = list(final_output_ids)
        while pending:
            output_id = pending.pop()
            stage = stage_by_output.get(output_id)
            if stage is None:
                continue
            for dependency_id in stage["dependency_output_ids"]:
                if dependency_id not in live_output_ids:
                    live_output_ids.add(dependency_id)
                    pending.append(dependency_id)

        liveness_supported = bool(final_output_ids)
        if not liveness_supported:
            live_output_ids = set(stage_by_output)

        live_stages = []
        for stage in self.stages:
            for output in stage["outputs"]:
                output["live"] = output["id"] in live_output_ids
                output["is_final_output"] = output["id"] in final_output_ids
            if any(output["live"] for output in stage["outputs"]):
                live_stages.append(stage)

        live_stage_ids = {stage["id"] for stage in live_stages}
        public_stages = []
        for stage in live_stages:
            dependencies = sorted(
                {
                    dependency_id.split(".out", 1)[0]
                    for dependency_id in stage["dependency_output_ids"]
                    if dependency_id.split(".out", 1)[0] in live_stage_ids
                }
            )
            public_stages.append(
                {
                    "id": stage["id"],
                    "ordinal": stage["ordinal"],
                    "op": stage["op"],
                    "credit_neutral": stage["credit_neutral"],
                    "dependencies": dependencies,
                    "dependency_output_ids": [
                        dependency_id
                        for dependency_id in stage["dependency_output_ids"]
                        if dependency_id in live_output_ids
                    ],
                    "outputs": [
                        {
                            "id": output["id"],
                            "path": output["path"],
                            "live": output["live"],
                            "is_final_output": output["is_final_output"],
                            **_public_probe(output["probe"]),
                        }
                        for output in stage["outputs"]
                        if output["live"]
                    ],
                }
            )

        hash_payload = [
            (
                stage["op"],
                stage["credit_neutral"],
                tuple(stage["dependencies"]),
                tuple(
                    (tuple(output["shape"]), output["dtype"], output["is_final_output"])
                    for output in stage["outputs"]
                ),
            )
            for stage in public_stages
        ]
        spec_hash = hashlib.sha256(repr(hash_payload).encode("utf-8")).hexdigest()
        spec = {
            "schema_version": STAGE_VALIDATION_SCHEMA_VERSION,
            "generated_online": True,
            "spec_hash": spec_hash,
            "raw_material_stage_count": self.material_stage_count,
            "live_stage_count": len(public_stages),
            "liveness_supported": liveness_supported,
            "final_output_mapped": bool(final_output_ids),
            "truncated": self.truncated,
            "stages": public_stages,
        }
        return spec, live_stages


class _TritonIntermediateTraceHook:
    """Track hidden pre-launch values and non-input post-launch observations."""

    def __init__(
        self,
        *,
        protected_storage_ptrs: set[int],
        seed: int,
        sample_count: int,
        max_observations: int,
        stage_write_credit: bool = True,
    ):
        self.protected_storage_ptrs = set(protected_storage_ptrs)
        self.stage_write_credit = stage_write_credit
        self.seed = int(seed)
        self.sample_count = int(sample_count)
        self.max_observations = int(max_observations)
        self.observations: list[dict[str, Any]] = []
        self.prelaunch_samples: dict[tuple[Any, ...], tuple[int, dict[str, Any]]] = {}
        self.kernel_names: list[str] = []
        self._orig_methods: list[tuple[Any, str, Any]] = []
        self._patched: set[tuple[int, str]] = set()
        self._seen: set[tuple[Any, ...]] = set()
        self._depth = threading.local()
        self._lock_acquired = False
        self.truncated = False

    def _before_launch(self, args, kwargs) -> dict[int, dict[str, Any] | None]:
        # Triton stores need not bump Tensor._version. Compare the same hidden
        # sample at both boundaries, without modifying arguments or cloning activations.
        before = {}
        for path, tensor in _iter_tensor_paths((args, kwargs), "arguments"):
            pointer = _storage_ptr(tensor)
            # Even a read-only, protected or aliased source can supply a copy.
            # Keep its earliest hidden sample independently of post-launch dedup.
            probe = _tensor_probe(tensor, seed=self.seed, sample_count=self.sample_count)
            if not probe["sample_supported"]:
                self.truncated = True
                continue
            key = (tuple(probe["shape"]), probe["dtype"], probe["sample_digest"])
            if key not in self.prelaunch_samples:
                if len(self.prelaunch_samples) >= self.max_observations:
                    self.truncated = True
                    break
                self.prelaunch_samples[key] = (len(self.kernel_names), probe)
            if pointer is None or pointer in self.protected_storage_ptrs:
                continue
            if pointer in before:
                # Two views/arguments share storage: no unique writer.
                before[pointer] = None
                continue
            if len(before) >= self.max_observations:
                self.truncated = True
                break
            probe["_argument_path"] = path
            probe["_offset"] = tensor.storage_offset()
            before[pointer] = probe
        return before

    def _capture(self, obj, args, kwargs, before=None) -> None:
        kernel_name = detect._get_kernel_name(getattr(obj, "fn", obj))
        self.kernel_names.append(kernel_name)
        launch_index = len(self.kernel_names) - 1
        tensors_seen_this_launch: set[int] = set()
        for path, tensor in _iter_tensor_paths((args, kwargs), "arguments"):
            pointer = _storage_ptr(tensor)
            if pointer is None or pointer in self.protected_storage_ptrs:
                continue
            if pointer in tensors_seen_this_launch:
                continue
            tensors_seen_this_launch.add(pointer)
            if len(self.observations) >= self.max_observations:
                self.truncated = True
                return
            probe = _tensor_probe(
                tensor,
                seed=self.seed,
                sample_count=self.sample_count,
            )
            evidence = "triton_non_input_argument_postlaunch"
            if self.stage_write_credit:
                prior = before.get(pointer) if before is not None else None
                if (
                    not prior or prior["_argument_path"] != path
                    or prior["_offset"] != tensor.storage_offset()
                    or not prior.get("sample_count") or not probe.get("sample_count")
                    or any(prior[key] != probe[key] for key in ("shape", "stride", "dtype"))
                ):
                    continue
                probe["_before"] = prior
                if prior["sample_digest"] == probe["sample_digest"]:
                    evidence = "triton_dependency_only"
                else:
                    evidence = "triton_sampled_write"
            dedupe_key = (
                pointer,
                tuple(probe["shape"]),
                probe["dtype"],
                probe.get("sample_digest"),
            )
            if dedupe_key in self._seen:
                continue
            self._seen.add(dedupe_key)
            self.observations.append(
                {
                    "id": f"candidate_{len(self.observations):04d}",
                    "evidence": evidence,
                    "kernel_name": kernel_name,
                    "launch_index": launch_index,
                    "path": path,
                    "probe": probe,
                }
            )

    def _patch_method(self, cls: Any, method_name: str) -> None:
        if cls is None:
            return
        key = (id(cls), method_name)
        if key in self._patched:
            return
        try:
            original = getattr(cls, method_name, None)
            if original is None:
                return

            def _recording_call(obj, *args, **kwargs):
                depth = int(getattr(self._depth, "value", 0))
                self._depth.value = depth + 1
                try:
                    before = (
                        self._before_launch(args, kwargs)
                        if self.stage_write_credit and depth == 0 else None
                    )
                    result = original(obj, *args, **kwargs)
                finally:
                    self._depth.value = depth
                if depth == 0:
                    self._capture(obj, args, kwargs, before)
                return result

            setattr(cls, method_name, _recording_call)
            self._orig_methods.append((cls, method_name, original))
            self._patched.add(key)
        except Exception:  # noqa: BLE001
            return

    def __enter__(self):
        _TRITON_PATCH_LOCK.acquire()
        self._lock_acquired = True
        classes = [
            detect._resolve_triton_jitfunction(),
            detect._resolve_triton_autotunedkernel(),
            detect._resolve_triton_autotuner(),
            detect._resolve_triton_cudakernel(),
        ]
        classes.extend(
            detect._resolve_triton_backend_kernels(
                [
                    ("triton.runtime.driver", "CUDAKernel"),
                    ("triton.backends.nvidia.driver", "CUDAKernel"),
                    ("triton.backends.cuda.driver", "CUDAKernel"),
                    ("triton.runtime.code_cache", "CUDAKernel"),
                    ("triton.backends.amd.driver", "HIPKernel"),
                    ("triton.backends.rocm.driver", "HIPKernel"),
                    ("triton.runtime.jit", "KernelInterface"),
                    ("triton.runtime.jit", "Kernel"),
                    ("triton.runtime.jit", "CompiledKernel"),
                    ("triton.runtime.launcher", "Launcher"),
                    ("triton.runtime.launcher", "KernelLauncher"),
                    ("triton.runtime.launcher", "KernelLauncherBase"),
                ]
            )
        )
        for cls in classes:
            for method_name in ("run", "launch", "__call__"):
                self._patch_method(cls, method_name)
        return self

    def __exit__(self, exc_type, exc, tb):
        for cls, method_name, original in reversed(self._orig_methods):
            try:
                setattr(cls, method_name, original)
            except Exception:  # noqa: BLE001
                pass
        self._orig_methods.clear()
        self._patched.clear()
        if self._lock_acquired:
            self._lock_acquired = False
            _TRITON_PATCH_LOCK.release()


def _probe_comparison(
    reference: dict[str, Any], candidate: dict[str, Any], *, atol: float, rtol: float
) -> dict[str, Any]:
    result = {
        "contract_match": False,
        "value_match": False,
        "max_abs_error": None,
        "mean_abs_error": None,
        "sample_pass_ratio": 0.0,
    }
    if (
        reference.get("shape") != candidate.get("shape")
        or reference.get("dtype") != candidate.get("dtype")
        or not reference.get("sample_supported")
        or not candidate.get("sample_supported")
        or reference.get("_sample_indices") != candidate.get("_sample_indices")
    ):
        return result
    result["contract_match"] = True
    expected = reference["_sample_values"]
    actual = candidate["_sample_values"]
    if expected.is_floating_point() or expected.is_complex():
        finite_match = torch.isfinite(expected) == torch.isfinite(actual)
        close = torch.isclose(expected, actual, atol=atol, rtol=rtol, equal_nan=False)
        passed = finite_match & close
        difference = torch.abs(expected - actual).to(torch.float64)
        finite_difference = difference[torch.isfinite(difference)]
        if finite_difference.numel():
            result["max_abs_error"] = float(finite_difference.max().item())
            result["mean_abs_error"] = float(finite_difference.mean().item())
    else:
        passed = expected == actual
        difference = torch.abs(expected - actual).to(torch.float64)
        if difference.numel():
            result["max_abs_error"] = float(difference.max().item())
            result["mean_abs_error"] = float(difference.mean().item())
    result["sample_pass_ratio"] = (
        float(passed.to(torch.float64).mean().item()) if passed.numel() else 1.0
    )
    result["value_match"] = bool(torch.all(passed).item())
    return result


def _candidate_output_observations(
    output: Any,
    *,
    seed: int,
    sample_count: int,
) -> list[dict[str, Any]]:
    observations = []
    for path, tensor in _iter_tensor_paths(output, "output"):
        observations.append(
            {
                "id": f"candidate_final_{len(observations):04d}",
                "evidence": "model_output",
                "kernel_name": None,
                "launch_index": None,
                "path": path,
                "probe": _tensor_probe(
                    tensor,
                    seed=seed,
                    sample_count=sample_count,
                ),
            }
        )
    return observations


def _align_stage_observations(
    live_stages: list[dict[str, Any]],
    candidate_observations: list[dict[str, Any]],
    *,
    atol: float,
    rtol: float,
    stage_write_credit: bool = True,
    prelaunch_samples: Iterable[tuple[int, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    reference_outputs = [
        {
            "stage_id": stage["id"],
            "stage_ordinal": stage["ordinal"],
            "library": stage["op"] in detect._SEMANTIC_COVERAGE_LIBRARY_OPS,
            "output": output,
        }
        for stage in live_stages
        # A no-op often has exactly the same samples as its producer. Do not
        # compete for its match, or give an extra launch credit for copying it.
        if not (stage_write_credit and stage["credit_neutral"])
        for output in stage["outputs"]
        if output["live"]
    ]
    used_reference_ids: set[str] = set()
    matches = []
    ambiguous = []
    last_direct_ordinal = -1
    visible = []
    if stage_write_credit:
        # A post-launch value is visible only to *subsequent* launches. Never
        # treat a sibling output as causal evidence about another output.
        visible = list(prelaunch_samples or ())
        for obs in candidate_observations:
            if obs["launch_index"] is not None:
                if prelaunch_samples is None and obs["probe"].get("_before"):
                    visible.append((obs["launch_index"], obs["probe"]["_before"]))
                visible.append((obs["launch_index"] + 1, obs["probe"]))
        candidate_observations = sorted(
            candidate_observations,
            key=lambda obs: (
                (1,) if obs["launch_index"] is None else
                (0, obs["launch_index"], obs["evidence"], obs["probe"]["sample_digest"])
            ),
        )

    current_launch = None
    ordinal_floor = -1
    claimed_this_launch: set[str] = set()
    for observation in candidate_observations:
        launch = observation["launch_index"]
        # Resolve siblings against the same reference set and ordering boundary.
        if not stage_write_credit or launch is None or launch != current_launch:
            used_reference_ids.update(claimed_this_launch)
            claimed_this_launch.clear()
            current_launch = launch
            ordinal_floor = last_direct_ordinal
        potentials = []
        for reference in reference_outputs:
            output = reference["output"]
            if output["id"] in used_reference_ids:
                continue
            if (
                observation["evidence"] == "model_output"
                and not output["is_final_output"]
            ):
                continue
            if (
                observation["evidence"] != "model_output"
                and reference["stage_ordinal"] < ordinal_floor
            ):
                continue
            comparison = _probe_comparison(
                output["probe"],
                observation["probe"],
                atol=atol,
                rtol=rtol,
            )
            if comparison["value_match"]:
                potentials.append((reference, comparison))

        if len(potentials) != 1:
            if len(potentials) > 1:
                ambiguous.append(
                    {
                        "candidate_observation_id": observation["id"],
                        "candidate_evidence": observation["evidence"],
                        "reference_output_ids": [
                            reference["output"]["id"]
                            for reference, _comparison in potentials
                        ],
                    }
                )
            continue

        reference, comparison = potentials[0]
        output_id = reference["output"]["id"]
        if output_id in claimed_this_launch:
            continue
        evidence = observation["evidence"]
        if stage_write_credit and evidence != "model_output":
            # Compare with the same tolerances as the positive match. A changed
            # destination alone cannot distinguish computation from a copy.
            if (
                reference["library"] or evidence != "triton_sampled_write"
                or not observation["probe"].get("_before")
                or any(
                    first <= launch and _probe_comparison(
                        reference["output"]["probe"], prior, atol=atol, rtol=rtol
                    )["value_match"]
                    for first, prior in visible
                )
            ):
                evidence = "triton_dependency_only"
        claimed_this_launch.add(output_id)
        if observation["evidence"] != "model_output":
            last_direct_ordinal = max(last_direct_ordinal, reference["stage_ordinal"])
        matches.append(
            {
                "stage_id": reference["stage_id"],
                "reference_output_id": output_id,
                "candidate_observation_id": observation["id"],
                "evidence": evidence,
                "kernel_name": observation["kernel_name"],
                "launch_index": observation["launch_index"],
                **comparison,
            }
        )

    direct_output_ids = {
        match["reference_output_id"]
        for match in matches
        if match["evidence"] not in ("model_output", "triton_dependency_only")
    }
    dependency_output_ids = {
        match["reference_output_id"]
        for match in matches if match["evidence"] == "triton_dependency_only"
    }
    final_output_ids = {
        match["reference_output_id"]
        for match in matches
        if match["evidence"] == "model_output"
    }
    stage_results = []
    direct_stage_count = 0
    eligible_stage_count = 0
    eligible_output_count = 0
    for stage in live_stages:
        library = stage["op"] in detect._SEMANTIC_COVERAGE_LIBRARY_OPS
        neutral = stage_write_credit and stage["credit_neutral"]
        required_ids = {output["id"] for output in stage["outputs"] if output["live"]}
        if not stage_write_credit or not (neutral or library):
            eligible_stage_count += 1
            eligible_output_count += len(required_ids)
        direct_ids = required_ids & direct_output_ids
        dependency_ids = required_ids & dependency_output_ids
        final_ids = required_ids & final_output_ids
        if neutral:
            status = "credit_neutral"
        elif required_ids and direct_ids == required_ids:
            status = "direct_custom_match"
            direct_stage_count += 1
        elif dependency_ids and direct_ids | dependency_ids == required_ids:
            status = "dependency_match"
        elif direct_ids:
            status = "partial_custom_match"
        elif final_ids == required_ids:
            status = "final_output_match"
        else:
            status = "unobserved"
        stage_results.append(
            {
                "stage_id": stage["id"],
                "op": stage["op"],
                "status": status,
                "required_output_count": len(required_ids),
                "direct_custom_matched_output_count": len(direct_ids),
                "final_matched_output_count": len(final_ids),
                **({
                    "library_stage": library,
                    "credit_neutral": neutral,
                    "dependency_matched_output_count": len(dependency_ids),
                } if stage_write_credit else {}),
            }
        )

    live_stage_count = len(live_stages)
    live_output_count = sum(item["required_output_count"] for item in stage_results)
    return {
        "match_method": (
            "sampled_write_v3" if stage_write_credit else "strict_contract_hidden_sample_v1"
        ),
        "live_stage_count": live_stage_count,
        "live_output_count": live_output_count,
        "eligible_stage_count": eligible_stage_count,
        "eligible_output_count": eligible_output_count,
        "direct_custom_matched_stage_count": direct_stage_count,
        "direct_custom_matched_output_count": len(direct_output_ids),
        "final_matched_output_count": len(final_output_ids),
        "direct_custom_stage_fraction": (
            direct_stage_count / eligible_stage_count if eligible_stage_count else 0.0
        ),
        "direct_custom_output_fraction": (
            len(direct_output_ids) / eligible_output_count if eligible_output_count else 0.0
        ),
        "matches": matches,
        "ambiguous_matches": ambiguous,
        "stage_results": stage_results,
    }


def _public_observation(observation: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (_public_probe(value) if key == "probe" else value)
        for key, value in observation.items()
    }


def _run_stage_trial(
    reference_model: torch.nn.Module,
    candidate_model: torch.nn.Module,
    inputs: tuple[Any, ...],
    *,
    seed: int,
    probe_seed: int,
    sample_count: int,
    max_stages: int,
    max_candidate_observations: int,
    atol: float,
    rtol: float,
    use_cuda: bool | None,
    reference_cache_dir: str | None = None,
    reference_cache_key: str | None = None,
    stage_write_credit: bool = True,
) -> dict[str, Any]:
    trial_result: dict[str, Any] = {
        "seed": int(seed),
        "supported": False,
        "status": "started",
        "input_fingerprint": detect._value_fingerprint(inputs),
    }
    reference_buffers = _snapshot_module_buffers(reference_model)
    candidate_buffers = _snapshot_module_buffers(candidate_model)
    reference_inputs = inputs
    candidate_inputs = tuple(_clone_value(value) for value in inputs)

    def trace_candidate():
        _restore_module_buffers(candidate_buffers)
        _set_replay_seed(seed)
        protected_ptrs = _storage_ptrs(candidate_inputs)
        protected_ptrs.update(_storage_ptrs(tuple(candidate_model.parameters())))
        protected_ptrs.update(_storage_ptrs(tuple(candidate_model.buffers())))
        candidate_trace = _TritonIntermediateTraceHook(
            protected_storage_ptrs=protected_ptrs,
            seed=probe_seed,
            sample_count=sample_count,
            max_observations=max_candidate_observations,
            stage_write_credit=stage_write_credit,
        )
        with torch.inference_mode(), candidate_trace:
            candidate_output = candidate_model(*candidate_inputs)
        if (use_cuda is None and torch.cuda.is_available()) or use_cuda is True:
            torch.cuda.synchronize()

        candidate_observations = list(candidate_trace.observations)
        candidate_observations.extend(
            _candidate_output_observations(
                candidate_output,
                seed=probe_seed,
                sample_count=sample_count,
            )
        )
        return candidate_trace, candidate_output, candidate_observations

    try:
        # A reference-first forward can leave the exact activation in the
        # allocator block returned by torch.empty. Sample before either
        # reference path and outside the per-key reference-cache lock.
        if stage_write_credit:
            candidate_trace, candidate_output, candidate_observations = trace_candidate()
        cache_enabled = bool(reference_cache_dir and reference_cache_key)
        cache_hit = False
        cache_digest = None
        cached_artifact = None
        cache_path = None
        lock_handle = None
        if cache_enabled:
            cache_digest = _reference_cache_digest(
                reference_cache_key,
                seed=seed,
                sample_count=sample_count,
                max_stages=max_stages,
            )
            cache_path = os.path.join(
                str(reference_cache_dir), cache_digest[:2], f"{cache_digest}.pt"
            )
            lock_path = f"{cache_path}.lock"
            os.makedirs(os.path.dirname(lock_path), mode=0o700, exist_ok=True)
            lock_handle = open(lock_path, "a+b")
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            cached_artifact = _load_reference_cache(cache_path, cache_digest)
            if (
                cached_artifact is not None
                and cached_artifact.get("input_fingerprint")
                == trial_result["input_fingerprint"]
            ):
                cache_hit = True
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                lock_handle.close()
                lock_handle = None
            else:
                cached_artifact = None

        _restore_module_buffers(reference_buffers)
        _set_replay_seed(seed)
        if cache_hit:
            with torch.inference_mode():
                reference_output = reference_model(*reference_inputs)
            stage_spec = cached_artifact["stage_spec"]
            live_stages = cached_artifact["live_stages"]
        else:
            reference_trace = _ReferenceStageTrace(
                seed=probe_seed,
                sample_count=sample_count,
                max_stages=max_stages,
            )
            with torch.inference_mode(), reference_trace:
                reference_output = reference_model(*reference_inputs)
            stage_spec, live_stages = reference_trace.build_spec(reference_output)
            if cache_enabled:
                _store_reference_cache(
                    cache_path,
                    {
                        "cache_schema_version": STAGE_REFERENCE_CACHE_SCHEMA_VERSION,
                        "cache_digest": cache_digest,
                        "input_fingerprint": trial_result["input_fingerprint"],
                        "stage_spec": stage_spec,
                        "live_stages": live_stages,
                    },
                )
        if lock_handle is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()
            lock_handle = None
        trial_result["reference_cache"] = (
            "hit" if cache_hit else "miss" if cache_enabled else "disabled"
        )
        if (use_cuda is None and torch.cuda.is_available()) or use_cuda is True:
            torch.cuda.synchronize()
        trial_result["stage_spec"] = stage_spec
        if not live_stages:
            trial_result.update(
                {
                    "status": "unsupported",
                    "error": "no_material_reference_stages",
                }
            )
            return trial_result

        if not stage_write_credit:
            candidate_trace, candidate_output, candidate_observations = trace_candidate()
        alignment = _align_stage_observations(
            live_stages,
            candidate_observations,
            atol=atol,
            rtol=rtol,
            stage_write_credit=stage_write_credit,
            prelaunch_samples=candidate_trace.prelaunch_samples.values(),
        )
        structure_issue = output_structure_error(reference_output, candidate_output)
        value_issue = structure_issue
        if not structure_issue:
            value_issue, _max_diff, _avg_diff = output_value_mismatch(
                reference_output,
                candidate_output,
                atol=atol,
                rtol=rtol,
            )
        trial_result.update(
            {
                "supported": True,
                "status": "completed",
                "final_contract_match": not bool(structure_issue),
                "final_value_match": not bool(value_issue),
                "candidate_trace": {
                    "triton_launch_count": len(candidate_trace.kernel_names),
                    "triton_kernel_names": sorted(set(candidate_trace.kernel_names)),
                    "observation_count": len(candidate_trace.observations),
                    "truncated": candidate_trace.truncated,
                    "observations": [
                        _public_observation(observation)
                        for observation in candidate_observations
                    ],
                },
                "comparison": alignment,
            }
        )
        return trial_result
    except Exception as error:  # noqa: BLE001
        trial_result.update(
            {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
        )
        return trial_result
    finally:
        try:
            if "lock_handle" in locals() and lock_handle is not None:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                lock_handle.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            _restore_module_buffers(reference_buffers)
        except Exception:  # noqa: BLE001
            pass
        try:
            _restore_module_buffers(candidate_buffers)
        except Exception:  # noqa: BLE001
            pass


def run_online_stage_validation(
    reference_model: torch.nn.Module,
    candidate_model: torch.nn.Module,
    *,
    input_factory: Callable[[int], Iterable[Any]],
    trial_seeds: Iterable[int],
    trials: int = 1,
    sample_count: int = 64,
    max_stages: int = 64,
    max_candidate_observations: int = 128,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    use_cuda: bool | None = None,
    reference_cache_dir: str | None = None,
    reference_cache_key: str | None = None,
    stage_write_credit: bool = True,
) -> dict[str, Any]:
    """Generate and compare per-input StageSpecs without affecting rewards."""
    requested = max(1, int(trials))
    seeds = [int(seed) for seed in trial_seeds]
    if not seeds:
        seeds = [42 + index for index in range(requested)]
    if len(seeds) < requested:
        seeds.extend(seeds[-1] + index + 1 for index in range(requested - len(seeds)))
    seeds = seeds[:requested]
    result: dict[str, Any] = {
        "schema_version": STAGE_VALIDATION_SCHEMA_VERSION,
        "mode": "shadow",
        "generated_online": True,
        "reward_eligible": False,
        "raw_intermediate_values_exported": False,
        "hidden_probe_indices": True,
        "reference_cache_enabled": bool(reference_cache_dir and reference_cache_key),
        "trials_requested": requested,
        "trials_completed": 0,
        "trial_seeds": seeds,
        "fresh_input_values_changed": None,
        "config": {
            "sample_count": int(sample_count),
            "max_stages": int(max_stages),
            "max_candidate_observations": int(max_candidate_observations),
            "atol": float(atol),
            "rtol": float(rtol),
        },
        "trials": [],
    }

    for seed in seeds:
        if reference_cache_dir and reference_cache_key:
            probe_digest = _reference_cache_digest(
                reference_cache_key,
                seed=seed,
                sample_count=max(1, int(sample_count)),
                max_stages=max(1, int(max_stages)),
            )
            probe_seed = int(probe_digest[:16], 16)
        else:
            probe_seed = secrets.randbits(64)
        try:
            inputs = tuple(input_factory(seed))
        except Exception as error:  # noqa: BLE001
            result["trials"].append(
                {
                    "seed": seed,
                    "supported": False,
                    "status": "input_error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            continue
        trial_result = _run_stage_trial(
            reference_model,
            candidate_model,
            inputs,
            seed=seed,
            probe_seed=probe_seed,
            sample_count=max(1, int(sample_count)),
            max_stages=max(1, int(max_stages)),
            max_candidate_observations=max(1, int(max_candidate_observations)),
            atol=float(atol),
            rtol=float(rtol),
            use_cuda=use_cuda,
            reference_cache_dir=reference_cache_dir,
            reference_cache_key=reference_cache_key,
            stage_write_credit=stage_write_credit,
        )
        result["trials"].append(trial_result)
        if trial_result.get("supported"):
            result["trials_completed"] += 1

    completed = [trial for trial in result["trials"] if trial.get("supported")]
    result["reference_cache_hits"] = sum(
        trial.get("reference_cache") == "hit" for trial in result["trials"]
    )
    result["reference_cache_misses"] = sum(
        trial.get("reference_cache") == "miss" for trial in result["trials"]
    )
    result["supported"] = bool(completed)
    if completed:
        result["final_value_pass_ratio"] = sum(
            bool(trial.get("final_value_match")) for trial in completed
        ) / len(completed)
        result["mean_direct_custom_stage_fraction"] = sum(
            float(trial["comparison"]["direct_custom_stage_fraction"])
            for trial in completed
        ) / len(completed)
        result["mean_direct_custom_output_fraction"] = sum(
            float(trial["comparison"]["direct_custom_output_fraction"])
            for trial in completed
        ) / len(completed)
    else:
        result["final_value_pass_ratio"] = 0.0
        result["mean_direct_custom_stage_fraction"] = 0.0
        result["mean_direct_custom_output_fraction"] = 0.0

    fingerprints = [
        trial.get("input_fingerprint")
        for trial in result["trials"]
        if trial.get("input_fingerprint")
    ]
    if len(fingerprints) > 1:
        result["fresh_input_values_changed"] = len(set(fingerprints)) > 1
    return result
