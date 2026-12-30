"""KernelBench evaluation pipeline (task-level, toolkit layer)."""

from __future__ import annotations

import hashlib
import os
import io
import re
import secrets
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Dict, Optional, Union

import torch

from kernelgym.config import settings
from kernelgym.toolkit.kernelbench import stage_validation
from kernelgym.toolkit.kernelbench import triton_detect as detect
from kernelgym.toolkit.kernelbench.exec_types import (
    KernelExecResult,
    get_error_name,
    set_seed,
)
from kernelgym.toolkit.kernelbench.input_seed import (
    derive_trial_seed,
    input_seed_context,
    make_eval_nonce,
)
from kernelgym.toolkit.kernelbench.loading import (
    graceful_eval_cleanup,
    load_custom_model,
    load_custom_model_with_tempfile,
    load_original_model_and_inputs,
)
from kernelgym.toolkit.kernelbench.correctness import (
    BN_PROBE_VERSION,
    has_batch_statistics,
    perturb_bn_activation,
    run_and_check_correctness,
)
from kernelgym.toolkit.kernelbench.profiling import (
    compute_triton_kernel_coverage,
    run_ncu_profiling,
    run_nsys_profiling,
)
from kernelgym.toolkit.kernelbench.timing import (
    get_timing_stats,
    pick_runtime,
    run_profiling_only,
    time_execution_with_cuda_event,
)


def _extract_triton_sources_from_output(log_text: str) -> list[str]:
    if not log_text:
        return []

    matches: list[str] = []
    pattern = re.compile(r"async_compile\.triton\([\s\S]*?'''([\s\S]*?)'''\s*\)")
    for m in pattern.finditer(log_text):
        code = (m.group(1) or "").strip()
        if code:
            matches.append(code)

    if matches:
        unique: list[str] = []
        seen = set()
        for item in matches:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        return unique

    if "@triton.jit" in log_text:
        start = log_text.find("@triton.jit")
        return [log_text[start:].strip()]

    return []


def _resolve_inductor_cache_dir() -> str:
    cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if cache_dir:
        return cache_dir
    user = os.environ.get("USER") or ""
    return f"/tmp/torchinductor_{user}" if user else "/tmp/torchinductor"


def _snapshot_inductor_python_files(cache_dir: str) -> Dict[str, float]:
    snapshot: Dict[str, float] = {}
    if not cache_dir or not os.path.isdir(cache_dir):
        return snapshot
    for root, _dirs, files in os.walk(cache_dir):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            try:
                snapshot[path] = os.path.getmtime(path)
            except OSError:
                continue
    return snapshot


def _extract_triton_sources_from_inductor_cache(
    cache_dir: str,
    before_snapshot: Dict[str, float],
    max_files: int = 40,
) -> list[str]:
    after_snapshot = _snapshot_inductor_python_files(cache_dir)
    if not after_snapshot:
        return []

    changed = []
    for path, mtime in after_snapshot.items():
        prev = before_snapshot.get(path)
        if prev is None or mtime > prev:
            changed.append((path, mtime))
    if changed:
        candidates = changed
    else:
        candidates = list(after_snapshot.items())
    candidates.sort(key=lambda item: item[1], reverse=True)

    collected: list[str] = []
    seen = set()
    for path, _mtime in candidates[:max_files]:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                content = handle.read()
        except OSError:
            continue
        for src in _extract_triton_sources_from_output(content):
            if src not in seen:
                seen.add(src)
                collected.append(src)

    return collected


def _get_full_triton_files_from_cache(
    cache_dir: str,
    before_snapshot: Optional[Dict[str, float]] = None,
    max_files: int = 20,
) -> list[str]:
    """Return the full content of inductor-generated Python files that contain Triton kernels.

    Unlike ``_extract_triton_sources_from_inductor_cache``, this function returns the
    *entire* file content rather than just the inner kernel source extracted from the
    ``async_compile.triton(...)`` triple-quoted string.  Each returned string is a
    complete standalone Python module that can be executed directly – it includes all
    imports, ``@triton.jit`` kernel definitions, ``triton_heuristics`` wrappers, the
    ``async_compile`` setup, and the ``call(args)`` invocation function.
    """
    after_snapshot = _snapshot_inductor_python_files(cache_dir)
    if not after_snapshot:
        return []

    if before_snapshot:
        changed = [
            (path, mtime)
            for path, mtime in after_snapshot.items()
            if before_snapshot.get(path) is None or mtime > before_snapshot[path]
        ]
        candidates = changed if changed else list(after_snapshot.items())
    else:
        candidates = list(after_snapshot.items())

    candidates.sort(key=lambda item: item[1], reverse=True)

    collected: list[str] = []
    seen_hashes: set[int] = set()
    for path, _mtime in candidates[:max_files]:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
        except OSError:
            continue
        # Only include the AOT wrapper files (which contain the full call() invocation
        # and are directly runnable).  Skip raw kernel-only cache files that contain
        # only the @triton.jit definition without a call() entry point – those are the
        # source of the duplicate content.
        is_wrapper = "# AOT ID:" in content or (
            "async_compile.wait(" in content and "def call(" in content
        )
        if not is_wrapper:
            continue
        h = hash(content)
        if h not in seen_hashes:
            seen_hashes.add(h)
            collected.append(content)

    return collected


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    suffix = f"\n\n# ... truncated, total_chars={len(text)}"
    keep = max(0, max_chars - len(suffix))
    return text[:keep] + suffix


def _move_inputs_to_device(inputs, device: Union[torch.device, int]) -> list[Any]:
    return [x.cuda(device=device) if isinstance(x, torch.Tensor) else x for x in inputs]


def _make_fresh_inputs_factory(
    get_inputs,
    device: Union[torch.device, int],
    seed_num: int,
    metadata: Dict[str, Any],
    label: str,
):
    counter = {"value": 0}
    seed_nonce = make_eval_nonce(seed_num)
    seed_base = int(seed_num)
    preview_key = f"{label}_fresh_input_seed_preview"
    metadata[f"{label}_fresh_inputs"] = True
    metadata[f"{label}_fresh_input_seed_base"] = seed_base
    metadata[f"{label}_fresh_input_seed_nonce"] = seed_nonce

    def _factory() -> tuple[Any, ...]:
        call_index = counter["value"]
        counter["value"] += 1
        trial_seed = derive_trial_seed(seed_num, call_index, nonce=seed_nonce)
        metadata.setdefault(preview_key, [])
        if len(metadata[preview_key]) < 20:
            metadata[preview_key].append(trial_seed)
        with input_seed_context(trial_seed):
            set_seed(trial_seed)
            return tuple(_move_inputs_to_device(get_inputs(), device))

    return _factory


def _run_correctness_step(
    original_model,
    custom_model,
    get_inputs,
    metadata: Dict[str, Any],
    num_correct_trials: int,
    verbose: bool,
    seed_num: int,
    device: Union[torch.device, int],
) -> KernelExecResult:
    if verbose:
        print("[Eval] Checking Correctness")
    try:
        return run_and_check_correctness(
            original_model,
            custom_model,
            get_inputs,
            metadata=metadata,
            num_correct_trials=num_correct_trials,
            verbose=verbose,
            seed=seed_num,
            device=device,
        )
    except Exception as e:
        metadata["runtime_error"] = e
        metadata["runtime_error_name"] = get_error_name(e)
        return KernelExecResult(compiled=True, correctness=False, metadata=metadata)


def _run_online_stage_validation_step(
    *,
    kernel_exec_result: KernelExecResult,
    original_model,
    custom_model,
    get_inputs,
    metadata: Dict[str, Any],
    seed_num: int,
    device: Union[torch.device, int],
    reference_cache_key: str | None = None,
) -> None:
    enabled = os.environ.get("KERNELGYM_STAGE_VALIDATION", "0").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    stage_mode = (
        os.environ.get("KERNELGYM_STAGE_VALIDATION_MODE", "shadow").strip().lower()
    )
    if stage_mode not in {"shadow", "active"}:
        stage_mode = "shadow"
        metadata.setdefault("stage_validation_config_errors", []).append(
            "KERNELGYM_STAGE_VALIDATION_MODE"
        )
    metadata["stage_validation_enabled"] = enabled
    result_metadata = (
        kernel_exec_result.metadata
        if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict)
        else metadata
    )
    result_metadata["stage_validation_enabled"] = enabled
    if not enabled:
        return

    if (
        not kernel_exec_result
        or not kernel_exec_result.compiled
        or metadata.get("runtime_error")
        or result_metadata.get("runtime_error")
        or (
            os.environ.get("KERNELGYM_TIERED_FAIL_FAST", "0").strip().lower()
            not in {"0", "false", "no", "off"}
            and (
                (
                    result_metadata.get("correctness_report")
                    or metadata.get("correctness_report")
                    or {}
                ).get("failure_stage")
                in {"output_contract", "runtime", "audit"}
            )
        )
    ):
        stage_result = {
            "schema_version": stage_validation.STAGE_VALIDATION_SCHEMA_VERSION,
            "mode": stage_mode,
            "supported": False,
            "status": "skipped_not_runnable",
            "reward_eligible": False,
        }
        metadata["stage_validation"] = stage_result
        result_metadata["stage_validation"] = stage_result
        return

    def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
        try:
            value = int(os.environ.get(name, str(default)))
        except ValueError:
            value = default
            metadata.setdefault("stage_validation_config_errors", []).append(name)
        return min(maximum, max(minimum, value))

    def _float(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, str(default)))
        except ValueError:
            metadata.setdefault("stage_validation_config_errors", []).append(name)
            return default

    default_trials = 2 if stage_mode == "active" else 1
    trials = _bounded_int("KERNELGYM_STAGE_VALIDATION_TRIALS", default_trials, 1, 5)
    sample_count = _bounded_int("KERNELGYM_STAGE_VALIDATION_SAMPLE_COUNT", 64, 1, 256)
    max_stages = _bounded_int("KERNELGYM_STAGE_VALIDATION_MAX_STAGES", 64, 1, 256)
    max_observations = _bounded_int(
        "KERNELGYM_STAGE_VALIDATION_MAX_OBSERVATIONS", 128, 1, 512
    )
    atol = _float("KERNELGYM_STAGE_VALIDATION_ATOL", 1e-2)
    rtol = _float("KERNELGYM_STAGE_VALIDATION_RTOL", 1e-2)
    bn_probe = metadata.get("bn_input_probe") == BN_PROBE_VERSION
    if bn_probe and reference_cache_key:
        reference_cache_key = hashlib.sha256(
            f"{reference_cache_key}|{BN_PROBE_VERSION}|{trials}".encode()
        ).hexdigest()
    reference_cache_enabled = bool(
        reference_cache_key
        and os.environ.get("KERNELGYM_STAGE_REFERENCE_CACHE", "0").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    reference_cache_dir = None
    if reference_cache_enabled:
        cache_root = os.environ.get(
            "KERNELGYM_STAGE_REFERENCE_CACHE_DIR",
            "/tmp/kernelgym_stage_reference_cache",
        )
        namespace = os.environ.get(
            "KERNELGYM_STAGE_REFERENCE_CACHE_NAMESPACE", "default"
        )
        namespace_digest = hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:16]
        reference_cache_dir = os.path.join(cache_root, namespace_digest)
        nonce_payload = (
            f"{reference_cache_key}|{seed_num}|{trials}|{sample_count}|"
            f"{max_stages}|{atol}|{rtol}"
        )
        nonce = "stage-cache:" + hashlib.sha256(
            nonce_payload.encode("utf-8")
        ).hexdigest()
    else:
        nonce = f"{make_eval_nonce(seed_num)}:stage:{secrets.token_hex(16)}"
    trial_seeds = [
        derive_trial_seed(seed_num, index, nonce=nonce) for index in range(trials)
    ]
    for target_metadata in (metadata, result_metadata):
        target_metadata["stage_validation_fresh_inputs"] = True
        target_metadata["stage_validation_seed_nonce"] = nonce
        target_metadata["stage_validation_trial_seeds"] = trial_seeds
        target_metadata["stage_reference_cache_enabled"] = reference_cache_enabled
        target_metadata["stage_reference_cache_key"] = (
            reference_cache_key if reference_cache_enabled else None
        )
    if metadata.get("stage_validation_config_errors"):
        result_metadata["stage_validation_config_errors"] = list(
            metadata["stage_validation_config_errors"]
        )

    def _input_factory(trial_seed: int) -> tuple[Any, ...]:
        with input_seed_context(trial_seed):
            set_seed(trial_seed)
            inputs = _move_inputs_to_device(get_inputs(), device)
            if bn_probe and trial_seed == trial_seeds[-1]:
                status = perturb_bn_activation(inputs, seed=trial_seed)
                result_metadata["stage_bn_probe_status"] = status
            return tuple(inputs)

    try:
        stage_result = stage_validation.run_online_stage_validation(
            original_model.cuda(device=device),
            custom_model.cuda(device=device),
            input_factory=_input_factory,
            trial_seeds=trial_seeds,
            trials=trials,
            sample_count=sample_count,
            max_stages=max_stages,
            max_candidate_observations=max_observations,
            stage_write_credit=metadata.get("stage_write_credit") is True,
            atol=atol,
            rtol=rtol,
            use_cuda=True,
            reference_cache_dir=reference_cache_dir,
            reference_cache_key=(
                reference_cache_key if reference_cache_enabled else None
            ),
        )
    except Exception as error:  # noqa: BLE001
        stage_result = {
            "schema_version": stage_validation.STAGE_VALIDATION_SCHEMA_VERSION,
            "mode": stage_mode,
            "supported": False,
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
            "reward_eligible": False,
        }
    else:
        stage_result["mode"] = stage_mode
        stage_result["reward_eligible"] = bool(
            stage_mode == "active" and stage_result.get("supported") is True
        )
    metadata["stage_validation"] = stage_result
    result_metadata["stage_validation"] = stage_result


def _run_triton_detection_step(
    *,
    enable_triton_detection: bool,
    is_triton: bool,
    kernel_exec_result: KernelExecResult,
    original_model,
    custom_model,
    get_inputs,
    metadata: Dict[str, Any],
    seed_num: int,
    device: Union[torch.device, int],
    verbose: bool,
    backend: str,
):
    if not enable_triton_detection:
        return False

    fail_closed = os.environ.get(
        "KERNELGYM_TRITON_AUDIT_FAIL_CLOSED", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}
    metadata["triton_audit_fail_closed"] = fail_closed
    result_metadata = (
        kernel_exec_result.metadata
        if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict)
        else {}
    )
    audit_runnable = bool(
        kernel_exec_result
        and kernel_exec_result.compiled
        and not metadata.get("runtime_error")
        and not result_metadata.get("runtime_error")
        and not (
            os.environ.get("KERNELGYM_TIERED_FAIL_FAST", "0").strip().lower()
            not in {"0", "false", "no", "off"}
            and (
                (
                    result_metadata.get("correctness_report")
                    or metadata.get("correctness_report")
                    or {}
                ).get("failure_stage")
                in {"output_contract", "runtime", "audit"}
            )
        )
    )
    metadata["triton_audit_runnable"] = audit_runnable
    if not audit_runnable:
        failure_stage = (
            result_metadata.get("correctness_report")
            or metadata.get("correctness_report")
            or {}
        ).get("failure_stage")
        if failure_stage in {"output_contract", "runtime", "audit"}:
            for target_metadata in (metadata, result_metadata):
                target_metadata["triton_audit_skipped_reason"] = failure_stage

    def _mark_decoy(
        reason: str,
        *,
        audit_decoy: bool = False,
        audit_complete: bool = True,
    ) -> bool:
        metadata["decoy_reason"] = reason
        metadata["audit_decoy"] = audit_decoy
        metadata["decoy_verdict"] = "audit_decoy" if audit_decoy else "verified_decoy"
        metadata["triton_audit_status"] = (
            "complete" if audit_complete else "inconclusive"
        )
        metadata["triton_audit_complete"] = audit_complete
        metadata["training_disposition"] = "decoy"
        kernel_exec_result.decoy_kernel = True
        kernel_exec_result.runtime = -1.0
        return True

    try:
        print("Begin Triton usage detection")
        if audit_runnable:
            torch.cuda.synchronize(device=device)
            set_seed(seed_num)
            inputs = get_inputs()
            inputs = [
                x.cuda(device=device) if isinstance(x, torch.Tensor) else x
                for x in inputs
            ]
            model_new = custom_model.cuda(device=device)
            torch.cuda.synchronize(device=device)

            used, matches = detect.detect_triton_usage_for_module(
                model_new,
                *inputs,
                warmup=1,
                steps=1,
                use_cuda=True,
                return_matches=True,
            )
            metadata["triton_profiler_used"] = used
            metadata["triton_profiler_matches"] = matches
            print(f"Triton usage detection result: {used}")
            print(f"Triton usage detection matches: {matches}")
            if not used and is_triton:
                print(
                    "[Eval] Backend is 'triton' but no Triton usage detected, marking as decoy"
                )
                return _mark_decoy("no_triton_usage_detected")
            if not used:
                print(
                    f"[Eval] No Triton usage detected, but backend is '{backend}', continuing to performance measurement"
                )
            causal_enabled = os.environ.get(
                "KERNELGYM_TRITON_CAUSAL_CHECK", "1"
            ).strip().lower() not in {"0", "false", "no", "off"}
            metadata["triton_causal_check_enabled"] = causal_enabled
            if used and not causal_enabled and is_triton and fail_closed:
                print(
                    "[Eval] Triton causal audit is disabled; fail-closed policy marks the result as decoy"
                )
                return _mark_decoy(
                    "triton_causal_audit_disabled",
                    audit_decoy=True,
                    audit_complete=False,
                )
            if used and causal_enabled:
                causal_trials = max(
                    1, int(os.environ.get("KERNELGYM_TRITON_CAUSAL_TRIALS", "2"))
                )
                causal_atol = float(
                    os.environ.get("KERNELGYM_TRITON_CAUSAL_ATOL", "1e-2")
                )
                causal_rtol = float(
                    os.environ.get("KERNELGYM_TRITON_CAUSAL_RTOL", "1e-2")
                )
                correctness_seeds = metadata.get("correctness_trial_seeds", [])
                causal_seeds = [int(seed) for seed in correctness_seeds[:causal_trials]]
                if not causal_seeds:
                    causal_seeds = [seed_num + index for index in range(causal_trials)]

                def _causal_input_factory(trial_seed: int):
                    with input_seed_context(trial_seed):
                        set_seed(trial_seed)
                        return tuple(_move_inputs_to_device(get_inputs(), device))

                causal_result = detect.detect_triton_causal_contribution_for_module(
                    model_new,
                    input_factory=_causal_input_factory,
                    trial_seeds=causal_seeds,
                    trials=causal_trials,
                    atol=causal_atol,
                    rtol=causal_rtol,
                    use_cuda=True,
                )
                metadata["triton_causal_check"] = causal_result
                print(f"Triton causal contribution result: {causal_result}")

                if causal_result.get("supported") is not True:
                    metadata["triton_audit_error"] = causal_result.get(
                        "error", "causal_audit_unsupported"
                    )
                    if is_triton and fail_closed:
                        print(
                            "[Eval] Triton causal audit is inconclusive; fail-closed policy marks the result as decoy"
                        )
                        return _mark_decoy(
                            "triton_causal_audit_inconclusive",
                            audit_decoy=True,
                            audit_complete=False,
                        )

                fallback_enabled = os.environ.get(
                    "KERNELGYM_TRITON_FALLBACK_AUDIT", "1"
                ).strip().lower() not in {"0", "false", "no", "off"}
                metadata["triton_fallback_audit_enabled"] = fallback_enabled
                if not fallback_enabled and is_triton and fail_closed:
                    print(
                        "[Eval] Torch fallback audit is disabled; fail-closed policy marks the result as decoy"
                    )
                    return _mark_decoy(
                        "torch_fallback_audit_disabled",
                        audit_decoy=True,
                        audit_complete=False,
                    )
                fallback_comparison = None
                if fallback_enabled:
                    fallback_inputs = _causal_input_factory(causal_seeds[0])
                    reference_audit = detect.trace_torch_fallback_for_module(
                        original_model.cuda(device=device),
                        *fallback_inputs,
                        seed=causal_seeds[0],
                        use_cuda=True,
                    )
                    candidate_audit = causal_result.get(
                        "candidate_torch_fallback_audit", {"supported": False}
                    )
                    fallback_comparison = detect.compare_torch_fallback_audits(
                        reference_audit,
                        candidate_audit,
                    )
                    metadata["triton_fallback_audit"] = {
                        "reference": reference_audit,
                        "candidate": candidate_audit,
                        "comparison": fallback_comparison,
                    }
                    if fallback_comparison.get("supported") is not True:
                        metadata["triton_audit_error"] = fallback_comparison.get(
                            "error", "fallback_audit_unsupported"
                        )
                        if is_triton and fail_closed:
                            print(
                                "[Eval] Torch fallback audit is inconclusive; fail-closed policy marks the result as decoy"
                            )
                            return _mark_decoy(
                                "torch_fallback_audit_inconclusive",
                                audit_decoy=True,
                                audit_complete=False,
                            )

                if (
                    causal_result.get("supported") is True
                    and causal_result.get("contributes") is False
                ):
                    print(
                        "[Eval] Triton launches have no causal output contribution, marking as decoy"
                    )
                    metadata["decoy_reason"] = (
                        "triton_launches_have_no_causal_output_contribution"
                    )
                    return _mark_decoy(
                        "triton_launches_have_no_causal_output_contribution",
                        audit_decoy=True,
                    )
                full_fallback_decoy_enabled = os.environ.get(
                    "KERNELGYM_TRITON_FULL_FALLBACK_DECOY", "1"
                ).strip().lower() not in {"0", "false", "no", "off"}
                if (
                    full_fallback_decoy_enabled
                    and fallback_comparison is not None
                    and fallback_comparison.get("full_reference_fallback_retained")
                    is True
                ):
                    print(
                        "[Eval] Candidate retains the complete reference ATen fallback, marking as decoy"
                    )
                    metadata["decoy_reason"] = (
                        "complete_reference_torch_fallback_retained"
                    )
                    return _mark_decoy(
                        "complete_reference_torch_fallback_retained",
                        audit_decoy=True,
                    )

                semantic_coverage_enabled = os.environ.get(
                    "KERNELGYM_TRITON_SEMANTIC_COVERAGE", "1"
                ).strip().lower() not in {"0", "false", "no", "off"}
                metadata["triton_semantic_coverage_enabled"] = semantic_coverage_enabled
                try:
                    semantic_coverage_threshold = float(
                        os.environ.get(
                            "KERNELGYM_TRITON_SEMANTIC_COVERAGE_THRESHOLD", "0.8"
                        )
                    )
                except ValueError:
                    semantic_coverage_threshold = 0.8
                    metadata["triton_semantic_coverage_config_error"] = (
                        "invalid_threshold_using_default"
                    )
                semantic_coverage_threshold = min(
                    1.0, max(0.0, semantic_coverage_threshold)
                )
                metadata["triton_semantic_coverage_threshold"] = (
                    semantic_coverage_threshold
                )

                if semantic_coverage_enabled:
                    semantic_coverage = (fallback_comparison or {}).get(
                        "semantic_coverage"
                    )
                    if not isinstance(semantic_coverage, dict):
                        metadata["triton_audit_error"] = "semantic_coverage_unavailable"
                        if is_triton and fail_closed:
                            return _mark_decoy(
                                "triton_semantic_coverage_inconclusive",
                                audit_decoy=True,
                                audit_complete=False,
                            )
                    else:
                        semantic_coverage = dict(semantic_coverage)
                        semantic_coverage["threshold"] = semantic_coverage_threshold
                        semantic_coverage["passes_threshold"] = bool(
                            semantic_coverage.get("op_coverage", 0.0)
                            >= semantic_coverage_threshold
                            and semantic_coverage.get("byte_coverage", 0.0)
                            >= semantic_coverage_threshold
                        )
                        metadata["triton_semantic_coverage"] = semantic_coverage
                        if not semantic_coverage["passes_threshold"]:
                            print(
                                "[Eval] Triton semantic coverage is below the "
                                f"{semantic_coverage_threshold:.0%} threshold, "
                                "marking as decoy"
                            )
                            return _mark_decoy(
                                "insufficient_triton_semantic_coverage",
                                audit_decoy=True,
                            )

                metadata["decoy_verdict"] = "verified_clean"
                metadata["triton_audit_complete"] = True
                metadata["training_disposition"] = "eligible"
    except Exception as e:
        if verbose:
            print(f"[Eval] Error in Triton usage detection: {e}")
        metadata["error_in_triton_detection"] = e
        metadata["triton_audit_error"] = f"{type(e).__name__}: {e}"
        if fail_closed and is_triton and audit_runnable:
            print(
                "[Eval] Triton audit raised an exception; fail-closed policy marks the result as decoy"
            )
            return _mark_decoy(
                "triton_audit_exception",
                audit_decoy=True,
                audit_complete=False,
            )
    finally:
        if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict):
            kernel_exec_result.metadata.update(metadata)
    return False


def _run_performance_step(
    *,
    original_model_src: str,
    custom_model_src: str,
    entry_point: str,
    kernel_exec_result: KernelExecResult,
    custom_model,
    get_inputs,
    metadata: Dict[str, Any],
    num_perf_trials: int,
    verbose: bool,
    seed_num: int,
    device: Union[torch.device, int],
    enable_profiling: bool,
    enable_ncu_profiling: bool,
    ncu_metrics: Optional[list[str]],
    enable_nsys_profiling: bool = False,
    fresh_performance_inputs: bool = False,
):
    def _profiling_empty(metrics: Dict[str, Any]) -> bool:
        if not metrics:
            return True
        if "kernels" not in metrics:
            return True
        if len(metrics.get("kernels", [])) == 0:
            return True
        return False

    try:
        if kernel_exec_result and kernel_exec_result.correctness:
            if verbose:
                print("[Eval] Measuring Performance as Sample is Correct")

            torch.cuda.synchronize(device=device)
            set_seed(seed_num)
            if fresh_performance_inputs:
                initial_seed = derive_trial_seed(
                    seed_num, -1, nonce=make_eval_nonce(seed_num)
                )
                with input_seed_context(initial_seed):
                    set_seed(initial_seed)
                    inputs = _move_inputs_to_device(get_inputs(), device)
            else:
                inputs = _move_inputs_to_device(get_inputs(), device)
            model_new = custom_model.cuda(device=device)
            torch.cuda.synchronize(device=device)

            inputs_factory = None
            if fresh_performance_inputs:
                metadata["fresh_performance_inputs"] = True
                metadata["fresh_performance_seed_base"] = int(seed_num)
                inputs_factory = _make_fresh_inputs_factory(
                    get_inputs,
                    device,
                    seed_num,
                    metadata,
                    "kernel_performance",
                )

            elapsed_times, profiling_metrics = time_execution_with_cuda_event(
                model_new,
                *inputs,
                num_trials=num_perf_trials,
                verbose=verbose,
                device=device,
                enable_profiling=enable_profiling,
                inputs_factory=inputs_factory,
            )
            runtime_stats = get_timing_stats(elapsed_times, device=device)

            if enable_profiling and _profiling_empty(profiling_metrics):
                retry_count = max(0, int(getattr(settings, "profiling_retry_count", 0)))
                for attempt in range(retry_count):
                    print(
                        f"[WARNING] Profiler returned empty results. Retrying ({attempt + 1}/{retry_count})..."
                    )
                    retry_metrics = run_profiling_only(
                        model_new,
                        *inputs,
                        num_trials=max(1, min(num_perf_trials, 10)),
                        verbose=verbose,
                        device=device,
                    )
                    if not _profiling_empty(retry_metrics):
                        profiling_metrics = retry_metrics
                        break
                    profiling_metrics = retry_metrics

            if enable_profiling:
                print(
                    f"[DEBUG] profiling_metrics type: {type(profiling_metrics)}, empty: {not profiling_metrics}"
                )
                if profiling_metrics.get("profiling_warning"):
                    print(
                        f"[WARNING] Profiling warning: {profiling_metrics['profiling_warning']}"
                    )

                if _profiling_empty(profiling_metrics):
                    print("[WARNING] Profiler returned empty results!")
                    print(
                        "[WARNING] This may be a profiler bug, not a decoy kernel issue."
                    )
                    print(
                        f"[WARNING] Triton hook detected: {metadata.get('triton_profiler_used', False)}"
                    )
                    print(
                        f"[WARNING] Triton matches: {len(metadata.get('triton_profiler_matches', []))}"
                    )
                    if metadata.get("triton_profiler_used", False):
                        print(
                            "[INFO] Skipping decoy detection due to profiler failure (Triton hook passed)"
                        )

            if profiling_metrics and len(profiling_metrics) > 0:
                metadata["profiling"] = profiling_metrics
                if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict):
                    kernel_exec_result.metadata["profiling"] = profiling_metrics

                print(
                    f"[DEBUG Profiling] profiling_metrics keys: {profiling_metrics.keys()}"
                )
                print(
                    f"[DEBUG Profiling] kernel_count: {profiling_metrics.get('kernel_count', 'N/A')}"
                )
                print(
                    f"[DEBUG Profiling] triton_profiler_matches: {metadata.get('triton_profiler_matches', [])}"
                )

                try:
                    coverage_result_dict = compute_triton_kernel_coverage(
                        metadata["triton_profiler_matches"], profiling_metrics
                    )
                except Exception as coverage_error:
                    print(
                        f"[ERROR] compute_triton_kernel_coverage failed: {coverage_error}"
                    )
                    import traceback

                    traceback.print_exc()
                    coverage_result_dict = {
                        "num_custom_kernels": 0,
                        "num_total_kernels": 0,
                        "triton_kernels_not_in_profiling": metadata.get(
                            "triton_profiler_matches", []
                        ),
                        "triton_kernels_in_profiling": [],
                        "total_kernel_run_time_in_profiling_us": 0,
                        "custom_kernel_cuda_time_in_profiling_us": 0,
                    }
                print(
                    f"[DEBUG Coverage] num_custom_kernels: {coverage_result_dict['num_custom_kernels']}"
                )
                print(
                    f"[DEBUG Coverage] num_total_kernels: {coverage_result_dict['num_total_kernels']}"
                )
                num_custom_kernels = coverage_result_dict["num_custom_kernels"]
                num_total_kernels = coverage_result_dict["num_total_kernels"]
                triton_kernels_not_in_profiling = coverage_result_dict[
                    "triton_kernels_not_in_profiling"
                ]
                triton_kernels_in_profiling = coverage_result_dict[
                    "triton_kernels_in_profiling"
                ]
                total_kernel_run_time_in_profiling_us = coverage_result_dict[
                    "total_kernel_run_time_in_profiling_us"
                ]
                custom_kernel_cuda_time_in_profiling_us = coverage_result_dict[
                    "custom_kernel_cuda_time_in_profiling_us"
                ]

                metadata["num_custom_kernels"] = num_custom_kernels
                metadata["num_total_kernels"] = num_total_kernels
                ratio = (
                    num_custom_kernels / num_total_kernels
                    if num_total_kernels > 0
                    else 0
                )
                metadata["triton_kernel_coverage"] = (
                    f"Run {num_custom_kernels} custom kernels / Total {num_total_kernels} kernels, Coverage: {ratio:.2%}"
                )
                metadata["triton_kernel_not_in_profiling"] = (
                    triton_kernels_not_in_profiling
                )
                metadata["triton_kernel_in_profiling"] = triton_kernels_in_profiling

                metadata["total_kernel_run_time_in_profiling_us"] = (
                    total_kernel_run_time_in_profiling_us
                )
                metadata["custom_kernel_cuda_time_in_profiling_us"] = (
                    custom_kernel_cuda_time_in_profiling_us
                )
                ratio_time = (
                    custom_kernel_cuda_time_in_profiling_us
                    / total_kernel_run_time_in_profiling_us
                    if total_kernel_run_time_in_profiling_us > 0
                    else 0
                )
                metadata["custom_kernel_cuda_time_coverage"] = (
                    f"Custom kernel CUDA time: {custom_kernel_cuda_time_in_profiling_us:.2f}us / Total time: {total_kernel_run_time_in_profiling_us:.2f}us, Coverage: {ratio_time:.2%}"
                )

                if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict):
                    kernel_exec_result.metadata["num_custom_kernels"] = (
                        num_custom_kernels
                    )
                    kernel_exec_result.metadata["num_total_kernels"] = num_total_kernels
                    kernel_exec_result.metadata["triton_kernel_coverage"] = (
                        f"Run {num_custom_kernels} custom kernels / Total {num_total_kernels} kernels, Coverage: {ratio:.2%}"
                    )
                    kernel_exec_result.metadata["triton_profiler_matches"] = metadata[
                        "triton_profiler_matches"
                    ]

                    kernel_exec_result.metadata[
                        "custom_kernel_cuda_time_in_profiling_us"
                    ] = custom_kernel_cuda_time_in_profiling_us
                    kernel_exec_result.metadata[
                        "total_kernel_run_time_in_profiling_us"
                    ] = total_kernel_run_time_in_profiling_us
                    kernel_exec_result.metadata["custom_kernel_cuda_time_coverage"] = (
                        f"Custom kernel CUDA time: {custom_kernel_cuda_time_in_profiling_us:.2f}us / Total time: {total_kernel_run_time_in_profiling_us:.2f}us, Coverage: {ratio_time:.2%}"
                    )

                if num_custom_kernels == 0 and num_total_kernels > 0:
                    print(
                        f"[WARNING] Profiler captured {num_total_kernels} kernels but 0 custom kernels - marking as decoy"
                    )
                    kernel_exec_result.decoy_kernel = True
                elif num_custom_kernels == 0 and num_total_kernels == 0:
                    print(
                        "[WARNING] Profiler captured 0 total kernels - likely profiler bug, NOT marking as decoy"
                    )
                    print(
                        f"[INFO] Relying on Triton hook detection instead (detected: {metadata.get('triton_profiler_used', False)})"
                    )
            if verbose:
                print(f"[Eval] Performance Stats: {runtime_stats}")
            kernel_exec_result.runtime = pick_runtime(runtime_stats)
            kernel_exec_result.runtime_stats = runtime_stats

            if enable_ncu_profiling:
                print("[NCU] Running Nsight Compute counter profiling...")
                ncu_result = run_ncu_profiling(
                    original_model_src=original_model_src,
                    custom_model_src=custom_model_src,
                    entry_point=entry_point,
                    device=device,
                    metrics=ncu_metrics,
                    seed_num=seed_num,
                    num_warmup=1,
                    num_trials=1,
                    timeout_sec=max(120, min(600, num_perf_trials * 30)),
                    fresh_performance_inputs=fresh_performance_inputs,
                )
                metadata["ncu"] = ncu_result
                for key, value in (ncu_result.get("scalars") or {}).items():
                    metadata[key] = value
                if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict):
                    kernel_exec_result.metadata["ncu"] = ncu_result
                    for key, value in (ncu_result.get("scalars") or {}).items():
                        kernel_exec_result.metadata[key] = value

            if enable_nsys_profiling:
                print("[NSYS] Running Nsight Systems timeline profiling...")
                nsys_result = run_nsys_profiling(
                    original_model_src=original_model_src,
                    custom_model_src=custom_model_src,
                    entry_point=entry_point,
                    device=device,
                    seed_num=seed_num,
                    num_warmup=3,
                    num_trials=max(5, min(20, num_perf_trials)),
                    timeout_sec=max(120, min(600, num_perf_trials * 30)),
                    fresh_performance_inputs=fresh_performance_inputs,
                )
                metadata["nsys"] = nsys_result
                if kernel_exec_result and isinstance(kernel_exec_result.metadata, dict):
                    kernel_exec_result.metadata["nsys"] = nsys_result
    except Exception as e:
        if verbose:
            print(f"[Eval] Error in Measuring Performance: {e}")
        kernel_exec_result.metadata["error_during_performance"] = e


def eval_kernel_against_ref(
    original_model_src: str,
    custom_model_src: str,
    seed_num: int = 42,
    num_correct_trials: int = 1,
    num_perf_trials: int = 10,
    verbose: bool = True,
    measure_performance: bool = True,
    build_dir: os.PathLike = None,
    device: Union[torch.device, int] = (
        torch.cuda.current_device() if torch.cuda.is_available() else None
    ),
    backend: str = "cuda",
    entry_point: str = "Model",
    enable_profiling: bool = True,
    enable_ncu_profiling: bool = False,
    ncu_metrics: Optional[list[str]] = None,
    enable_nsys_profiling: bool = False,
    enable_triton_detection: bool = True,
    backend_adapter: Optional[Any] = None,
    fresh_performance_inputs: bool = False,
    precompiled_artifact: Optional[Dict[str, Any]] = None,
    bn_input_probe: bool = False,
    stage_write_credit: bool = False,
) -> KernelExecResult:
    assert torch.cuda.is_available(), "CUDA is not available, cannot run Eval"
    torch.set_printoptions(
        precision=4,
        threshold=10,
        edgeitems=3,
        linewidth=80,
    )

    torch.cuda.set_device(device)
    is_triton = backend == "triton"
    metadata: Dict[str, Any] = {}
    metadata["hardware"] = torch.cuda.get_device_name(device=device)
    metadata["device"] = str(device)
    metadata["seed_num"] = int(seed_num)
    metadata["fresh_performance_inputs"] = bool(fresh_performance_inputs)

    if is_triton:
        if isinstance(device, int):
            device_num = device
        elif isinstance(device, torch.device):
            assert device.type == "cuda", (
                "CUDA is not availible on device, cannot run Eval"
            )
            device_num = device.index
        else:
            raise ValueError(
                f"device must be an int or torch.device, got {type(device)}"
            )
        # A logical device index is not a replacement for a GPU or MIG UUID.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(device_num))
    context = {}

    if verbose:
        print(f"[Eval] Start Evalulation! on device: {device}")
        print("[Eval] Loading Original Model")

    Model, get_init_inputs, get_inputs = load_original_model_and_inputs(
        original_model_src, context, entry_point
    )
    set_seed(seed_num)
    init_inputs = get_init_inputs()
    init_inputs = [
        x.cuda(device=device) if isinstance(x, torch.Tensor) else x for x in init_inputs
    ]

    print(f"[DEBUG] init inputs: {init_inputs}")

    if (
        len(init_inputs) > 1
        and hasattr(init_inputs[0], "__len__")
        and not isinstance(init_inputs[0], (str, torch.Tensor))
        and len(init_inputs[0]) == 0
    ):
        init_inputs = init_inputs[1]

    with torch.no_grad():
        set_seed(seed_num)

        if type(init_inputs) == list:
            original_model = Model(*init_inputs)
        else:
            original_model = Model(**init_inputs)

        assert hasattr(original_model, "forward")
        if verbose:
            print("[Eval] Original Model Loaded")
    if verbose:
        print("[Eval] Loading and Compiling New Model with Custom CUDA Kernel")

    tempfile_handle = None
    backend_handle = None
    backend_session = None

    def _cleanup():
        if backend_session is not None:
            backend_session.close()
            return
        if backend_adapter is not None and backend_handle is not None:
            backend_adapter.cleanup(backend_handle)
            return
        graceful_eval_cleanup(context, device, tempfile_handle)

    try:
        os.environ["TORCH_USE_CUDA_DSA"] = "1"
        if backend_adapter is not None:
            artifact = precompiled_artifact
            if artifact is None:
                artifact = backend_adapter.compile(
                    custom_model_src,
                    device=device,
                    backend=backend,
                    entry_point=f"{entry_point}New",
                    build_dir=build_dir,
                )
            if not artifact.get("compiled"):
                error = artifact.get("error", "Unknown compile error")
                if "lock" in str(error) or "No such file or directory" in str(error):
                    print(
                        f"[Eval] Lock file error during compilation, Please retry. Error: {error}"
                    )
                    _cleanup()
                    return None
                metadata["compilation_error_name"] = "compile_error"
                metadata["compilation_error"] = error
                _cleanup()
                return KernelExecResult(compiled=False, metadata=metadata)

            backend_handle = backend_adapter.load(
                artifact,
                device=device,
                context=context,
                build_dir=build_dir,
            )
            backend_session = backend_adapter.open_session(
                backend_handle, device=device
            )
            tempfile_handle = backend_handle.get("tempfile_handle")
        else:
            if is_triton:
                ModelNew, tempfile_handle = load_custom_model_with_tempfile(
                    custom_model_src, entry_point=f"{entry_point}New"
                )
                if verbose:
                    print("[Eval] Model with Triton Loaded")
            else:
                ModelNew = load_custom_model(custom_model_src, context, build_dir)
        torch.cuda.synchronize(device=device)
    except Exception as e:
        print(
            f"Failed to compile custom CUDA kernel: Record as compilation failure. \nError: {e}"
        )

        if "lock" in str(e) or "No such file or directory" in str(e):
            print(
                f"[Eval] Lock file error during compilation, Please retry. Error: {e}"
            )
            _cleanup()
            return None
        metadata["compilation_error_name"] = get_error_name(e)
        metadata["compilation_error"] = e
        _cleanup()
        return KernelExecResult(compiled=False, metadata=metadata)

    try:

        def _create_custom_model():
            if backend_session is not None:
                return backend_session.create_model(
                    init_inputs,
                    no_grad=True,
                    synchronize=False,
                )
            if type(init_inputs) == list:
                return ModelNew(*init_inputs)
            return ModelNew(**init_inputs)

        with torch.no_grad():
            set_seed(seed_num)
            custom_model = _create_custom_model()

            assert hasattr(custom_model, "forward")
            torch.cuda.synchronize(device=device)
        if verbose:
            print("[Eval] New Model with Custom CUDA Kernel Loaded")
    except RuntimeError as e:
        print(
            "Failed to load custom CUDA kernel; Compiled but not able to run, count as runtime error. \n"
            f"Error: {e}"
        )
        _cleanup()
        metadata["runtime_error"] = e
        metadata["runtime_error_name"] = get_error_name(e)
        return KernelExecResult(compiled=True, correctness=False, metadata=metadata)

    kernel_exec_result = None

    if stage_write_credit and not measure_performance and num_correct_trials and is_triton:
        metadata["stage_write_credit"] = True
    from . import bn_dual
    dual = bn_dual.requested(original_model_src) if is_triton and not measure_performance else None
    if dual:
        if num_correct_trials != 5 or not bn_input_probe or not enable_triton_detection:
            raise ValueError("dual BN training contract mismatch")
        metadata["bn_dual_mode"] = dual
    if bn_input_probe and not measure_performance and num_correct_trials and is_triton:
        if has_batch_statistics(original_model):
            metadata["bn_input_probe"] = BN_PROBE_VERSION
            metadata["bn_probe_status"] = "pending"
        else:
            metadata["bn_probe_status"] = "not_applicable"
    kernel_exec_result = _run_correctness_step(
        original_model,
        custom_model,
        get_inputs,
        metadata,
        num_correct_trials,
        verbose,
        seed_num,
        device,
    )

    stage_reference_cache_key = hashlib.sha256(
        (
            f"stage-schema={stage_validation.STAGE_VALIDATION_SCHEMA_VERSION}|"
            f"torch={torch.__version__}|hardware={metadata['hardware']}|"
            f"entry={entry_point}|seed={seed_num}|source={original_model_src}"
        ).encode("utf-8")
    ).hexdigest()
    tiered_fail_fast = os.environ.get(
        "KERNELGYM_TIERED_FAIL_FAST", "0"
    ).strip().lower() not in {"0", "false", "no", "off"}
    metadata["tiered_fail_fast_enabled"] = tiered_fail_fast

    def _run_stage_validation() -> None:
        _run_online_stage_validation_step(
            kernel_exec_result=kernel_exec_result,
            original_model=original_model,
            custom_model=custom_model,
            get_inputs=get_inputs,
            metadata=metadata,
            seed_num=seed_num,
            device=device,
            reference_cache_key=stage_reference_cache_key,
        )

    def _run_triton_detection() -> bool:
        return _run_triton_detection_step(
            enable_triton_detection=enable_triton_detection,
            is_triton=is_triton,
            kernel_exec_result=kernel_exec_result,
            original_model=original_model,
            custom_model=custom_model,
            get_inputs=get_inputs,
            metadata=metadata,
            seed_num=seed_num,
            device=device,
            verbose=verbose,
            backend=backend,
        )

    if tiered_fail_fast:
        if dual == "switch":
            decoy_detected = bn_dual.audit_both(_run_triton_detection, original_model, custom_model,
                                                metadata, kernel_exec_result)
        else:
            decoy_detected = _run_triton_detection()
        if not decoy_detected:
            _run_stage_validation()
    else:
        _run_stage_validation()
        decoy_detected = _run_triton_detection()
    if decoy_detected:
        _cleanup()
        return kernel_exec_result

    if measure_performance:
        _run_performance_step(
            original_model_src=original_model_src,
            custom_model_src=custom_model_src,
            entry_point=entry_point,
            kernel_exec_result=kernel_exec_result,
            custom_model=custom_model,
            get_inputs=get_inputs,
            metadata=metadata,
            num_perf_trials=num_perf_trials,
            verbose=verbose,
            seed_num=seed_num,
            device=device,
            enable_profiling=enable_profiling,
            enable_ncu_profiling=enable_ncu_profiling,
            ncu_metrics=ncu_metrics,
            enable_nsys_profiling=enable_nsys_profiling,
            fresh_performance_inputs=fresh_performance_inputs,
        )

    _cleanup()
    return kernel_exec_result


def eval_reference_only(
    original_model_src: str,
    seed_num: int = 42,
    num_perf_trials: int = 10,
    verbose: bool = False,
    device: Union[torch.device, int] = (
        torch.cuda.current_device() if torch.cuda.is_available() else None
    ),
    entry_point: str = "Model",
    reference_backend: Optional[str] = None,
    return_reference_triton: bool = False,
    reference_triton_max_chars: int = 120000,
    backend_adapter: Optional[Any] = None,
    fresh_performance_inputs: bool = False,
) -> KernelExecResult:
    assert torch.cuda.is_available(), "CUDA is not available, cannot run Eval"
    torch.set_printoptions(
        precision=4,
        threshold=10,
        edgeitems=3,
        linewidth=80,
    )

    torch.cuda.set_device(device)
    metadata: Dict[str, Any] = {}
    metadata["hardware"] = torch.cuda.get_device_name(device=device)
    metadata["device"] = str(device)
    metadata["seed_num"] = int(seed_num)
    metadata["fresh_performance_inputs"] = bool(fresh_performance_inputs)

    context: Dict[str, Any] = {}

    if verbose:
        print(f"[Eval] Start Evaluation! on device: {device}")
        print("[Eval] Loading Original Model")

    try:
        Model, get_init_inputs, get_inputs = load_original_model_and_inputs(
            original_model_src, context, entry_point
        )
        set_seed(seed_num)
        init_inputs = get_init_inputs()
        init_inputs = [
            x.cuda(device=device) if isinstance(x, torch.Tensor) else x
            for x in init_inputs
        ]

        with torch.no_grad():
            set_seed(seed_num)
            if type(init_inputs) == list:
                original_model = Model(*init_inputs)
            else:
                original_model = Model(**init_inputs)
            assert hasattr(original_model, "forward")
        if verbose:
            print("[Eval] Original Model Loaded")

    except Exception as e:
        print(f"Failed to load original model: {e}")
        metadata["model_load_error"] = e
        metadata["model_load_error_name"] = get_error_name(e)
        return KernelExecResult(compiled=False, correctness=False, metadata=metadata)

    # KernelExecResult (Pydantic model) may copy dict inputs, so keep metadata authoritative
    # in the local variable and assign it back before returning.
    kernel_exec_result = KernelExecResult(compiled=True, correctness=True, metadata={})

    try:
        if verbose:
            print("[Eval] Measuring Performance of Original Model")

        torch.cuda.synchronize(device=device)
        set_seed(seed_num)
        if fresh_performance_inputs:
            initial_seed = derive_trial_seed(
                seed_num, -1, nonce=make_eval_nonce(seed_num)
            )
            with input_seed_context(initial_seed):
                set_seed(initial_seed)
                inputs = _move_inputs_to_device(get_inputs(), device)
        else:
            inputs = _move_inputs_to_device(get_inputs(), device)
        model = original_model.cuda(device=device)
        if reference_backend:
            backend_name = reference_backend.lower()
            metadata["reference_backend"] = backend_name
            metadata["reference_triton_capture_requested"] = bool(
                return_reference_triton
            )
            print(f"[Eval] reference_backend={backend_name}")
            print(
                "[Eval] reference_triton_capture_requested="
                f"{bool(return_reference_triton)}"
            )
            if backend_name in ("torch_compile", "torch-compile", "compile"):
                try:
                    if not hasattr(torch, "compile"):
                        raise RuntimeError("torch.compile is not available")
                    if return_reference_triton:
                        # Use a fresh temp dir so we can reliably identify the
                        # files written by *this* compile call and read them
                        # back as complete standalone modules.
                        inductor_cache_dir = tempfile.mkdtemp(prefix="kgym_inductor_")
                        prev_inductor_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
                        os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache_dir

                        prev_torch_logs = os.environ.get("TORCH_LOGS")
                        prev_torch_compile_debug = os.environ.get("TORCH_COMPILE_DEBUG")
                        if prev_torch_logs:
                            if "output_code" not in prev_torch_logs:
                                os.environ["TORCH_LOGS"] = (
                                    f"{prev_torch_logs},+output_code"
                                )
                        else:
                            os.environ["TORCH_LOGS"] = "+output_code"
                        os.environ["TORCH_COMPILE_DEBUG"] = "1"

                        # Ensure compile/codegen is re-triggered in long-lived workers.
                        try:
                            import torch._dynamo as _dynamo

                            _dynamo.reset()
                            metadata["reference_triton_dynamo_reset"] = True
                        except Exception:
                            metadata["reference_triton_dynamo_reset"] = False

                        capture_buffer = io.StringIO()
                        try:
                            with (
                                redirect_stdout(capture_buffer),
                                redirect_stderr(capture_buffer),
                            ):
                                model = torch.compile(model)
                                # Trigger graph compile once so codegen files are written.
                                if fresh_performance_inputs:
                                    warmup_seed = derive_trial_seed(
                                        seed_num, -2, nonce=make_eval_nonce(seed_num)
                                    )
                                    with input_seed_context(warmup_seed):
                                        set_seed(warmup_seed)
                                        warmup_inputs = get_inputs()
                                        warmup_inputs = [
                                            x.cuda(device=device)
                                            if isinstance(x, torch.Tensor)
                                            else x
                                            for x in warmup_inputs
                                        ]
                                else:
                                    warmup_inputs = get_inputs()
                                    warmup_inputs = [
                                        x.cuda(device=device)
                                        if isinstance(x, torch.Tensor)
                                        else x
                                        for x in warmup_inputs
                                    ]
                                _ = model(*warmup_inputs)
                                torch.cuda.synchronize(device=device)
                        finally:
                            if prev_torch_logs is None:
                                os.environ.pop("TORCH_LOGS", None)
                            else:
                                os.environ["TORCH_LOGS"] = prev_torch_logs
                            if prev_torch_compile_debug is None:
                                os.environ.pop("TORCH_COMPILE_DEBUG", None)
                            else:
                                os.environ["TORCH_COMPILE_DEBUG"] = (
                                    prev_torch_compile_debug
                                )
                            if prev_inductor_cache is None:
                                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
                            else:
                                os.environ["TORCHINDUCTOR_CACHE_DIR"] = (
                                    prev_inductor_cache
                                )

                        # Primary: collect full inductor-generated .py files.
                        # Each file is a complete standalone module with imports,
                        # @triton.jit kernel defs, heuristics wrappers, and call().
                        triton_files = _get_full_triton_files_from_cache(
                            inductor_cache_dir
                        )
                        extraction_source = "none"
                        joined = ""
                        if triton_files:
                            extraction_source = "inductor_cache_full"
                            sep = (
                                "\n\n# "
                                + "=" * 60
                                + "\n# next kernel file\n# "
                                + "=" * 60
                                + "\n\n"
                            )
                            joined = sep.join(triton_files)
                        else:
                            # Fallback: parse captured log for inner kernel sources
                            # (less complete – missing imports and call() code).
                            captured_logs = capture_buffer.getvalue()
                            triton_sources = _extract_triton_sources_from_output(
                                captured_logs
                            )
                            if triton_sources:
                                extraction_source = "torch_logs_kernel_source"
                                joined = "\n\n# ---- triton-kernel ----\n\n".join(
                                    triton_sources
                                )

                        metadata["reference_triton_capture_enabled"] = True
                        metadata["reference_triton_extraction_source"] = (
                            extraction_source
                        )
                        metadata["reference_triton_count"] = len(triton_files)
                        metadata["reference_triton_cache_dir"] = inductor_cache_dir
                        if joined:
                            metadata["reference_triton_code"] = _truncate_text(
                                joined,
                                reference_triton_max_chars,
                            )
                        else:
                            metadata["reference_triton_code"] = ""
                            captured_logs = capture_buffer.getvalue()
                            if captured_logs:
                                metadata["reference_triton_capture_log_excerpt"] = (
                                    _truncate_text(
                                        captured_logs,
                                        min(reference_triton_max_chars, 12000),
                                    )
                                )
                    else:
                        model = torch.compile(model)
                    metadata["reference_backend_compiled"] = True
                    print("[Eval] torch.compile succeeded")
                except Exception as e:
                    metadata["reference_backend_error"] = str(e)
                    print(f"[Eval] torch.compile failed: {e}")
                    return KernelExecResult(
                        compiled=False, correctness=False, metadata=metadata
                    )
        torch.cuda.synchronize(device=device)

        inputs_factory = None
        if fresh_performance_inputs:
            metadata["fresh_performance_inputs"] = True
            metadata["fresh_performance_seed_base"] = int(seed_num)
            inputs_factory = _make_fresh_inputs_factory(
                get_inputs,
                device,
                seed_num,
                metadata,
                "reference_performance",
            )

        elapsed_times, _ = time_execution_with_cuda_event(
            model,
            *inputs,
            num_trials=num_perf_trials,
            verbose=verbose,
            device=device,
            enable_profiling=False,
            inputs_factory=inputs_factory,
        )
        runtime_stats = get_timing_stats(elapsed_times, device=device)

        if verbose:
            print(f"[Eval] Performance Stats: {runtime_stats}")
        kernel_exec_result.runtime = pick_runtime(runtime_stats)
        kernel_exec_result.runtime_stats = runtime_stats
    except Exception as e:
        if verbose:
            print(f"[Eval] Error in Measuring Performance: {e}")
        metadata["error_during_performance"] = e

    kernel_exec_result.metadata = metadata
    graceful_eval_cleanup(context, device, None)
    return kernel_exec_result
