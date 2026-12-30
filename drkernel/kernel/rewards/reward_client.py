"""
Hybrid Kernel reward client (composed implementation):
- External API matches KernelServer (/evaluate submit, /status poll, /results fetch).
- Concurrency and rate limiting use the sandbox fusion Ray worker pool + global token bucket.
- Does not inherit Enhanced; it directly reuses the core request/poll/reward logic to keep behavior aligned,
  leaving observability to be added later if needed.

Two-level timeout design:
1. task_timeout (in payload["timeout"]): Server-side execution limit for kernel evaluation
2. task_timeout_in_client: Client-side polling timeout including queue wait time
Invariant: task_timeout_in_client >= task_timeout (client waits longer due to queuing)
"""

from __future__ import annotations

import asyncio
import time
import logging
import json
import math
from typing import Any, Dict, List, Optional, Tuple
import random
from uuid import uuid4

import httpx
import ray

from verl.tools.sandbox_fusion_tools import TokenBucketWorker


logger = logging.getLogger(__name__)


def _coerce_finite_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clamp_unit(value: Any, default: float = 0.0) -> float:
    return min(max(_coerce_finite_float(value, default), 0.0), 1.0)


def _correctness_structure_score(structure: Any) -> Optional[float]:
    if not isinstance(structure, dict) or structure.get("metrics_available") is False:
        return None

    tensor_type_match = _clamp_unit(structure.get("tensor_type_match_ratio"))
    # Rank/shape/dtype ratios default to 1 when there are no comparable tensor
    # pairs. Gate them by tensor-type compatibility so a type mismatch cannot
    # masquerade as an almost-perfect output contract.
    rank_match = tensor_type_match * _clamp_unit(structure.get("rank_match_ratio"))
    dimension_match = tensor_type_match * _clamp_unit(
        structure.get("dimension_match_ratio")
    )
    dtype_match = tensor_type_match * _clamp_unit(structure.get("dtype_match_ratio"))
    components = (
        (1.0 if structure.get("leaf_count_match") is True else 0.0, 0.10),
        (_clamp_unit(structure.get("container_type_match_ratio")), 0.05),
        (_clamp_unit(structure.get("dict_keys_match_ratio")), 0.05),
        (tensor_type_match, 0.10),
        (rank_match, 0.20),
        (dimension_match, 0.40),
        (dtype_match, 0.10),
    )
    return sum(value * weight for value, weight in components)


def _correctness_shape_score(structure: Any) -> Optional[float]:
    """Score output shape only; dtype, container type, and values are excluded."""
    if not isinstance(structure, dict) or structure.get("metrics_available") is False:
        return None
    if structure.get("leaf_count_match") is not True:
        return 0.0

    tensor_type_match = _clamp_unit(structure.get("tensor_type_match_ratio"))
    rank_match = _clamp_unit(structure.get("rank_match_ratio"))
    dimension_match = _clamp_unit(structure.get("dimension_match_ratio"))
    return tensor_type_match * min(rank_match, dimension_match)


def _correctness_value_trial_score(value_report: Any) -> Optional[float]:
    if not isinstance(value_report, dict) or not value_report.get("comparable", False):
        return None
    if value_report.get("all_values_match") is True:
        return 1.0

    leaf_count = max(int(value_report.get("leaf_count") or 0), 0)
    if leaf_count == 0:
        return 0.0
    matched_leaf_count = min(
        max(int(value_report.get("matched_leaf_count") or 0), 0),
        leaf_count,
    )
    mismatch_score = 0.0
    for mismatch in value_report.get("mismatches") or []:
        metrics = mismatch.get("tensor_metrics") if isinstance(mismatch, dict) else None
        if not isinstance(metrics, dict) or not metrics.get("metrics_available", False):
            continue
        element_pass = _clamp_unit(metrics.get("element_pass_ratio"))
        normalized_mae = _coerce_finite_float(
            metrics.get("finite_normalized_mae"),
            float("inf"),
        )
        normalized_quality = (
            1.0 / (1.0 + max(normalized_mae, 0.0))
            if math.isfinite(normalized_mae)
            else 0.0
        )
        finite_status = _clamp_unit(metrics.get("finite_status_match_ratio"))
        # Multiplicative coupling prevents zero-heavy outputs from receiving a
        # large score solely because many elements happen to pass allclose.
        tensor_score = (
            0.8 * math.sqrt(element_pass * normalized_quality)
            + 0.2 * normalized_quality
        ) * finite_status
        mismatch_score += _clamp_unit(tensor_score)

    return _clamp_unit((matched_leaf_count + mismatch_score) / leaf_count)


def _correctness_shaping_metrics(
    metadata: Dict[str, Any], config: Any
) -> Dict[str, Any]:
    report = metadata.get("correctness_report")
    enabled = bool(getattr(config, "enable", False))
    mode = str(getattr(config, "mode", "contract_value_trial")).strip().lower()
    result: Dict[str, Any] = {
        "correctness_shaping_enabled": enabled,
        "correctness_shaping_mode": mode,
        "correctness_report_present": isinstance(report, dict),
        "correctness_shape_score": 0.0,
        "correctness_shape_reward": 0.0,
        "correctness_contract_score": 0.0,
        "correctness_value_score": 0.0,
        "correctness_trial_score": 0.0,
        "correctness_shaping_score": 0.0,
        "correctness_contract_reward": 0.0,
        "correctness_value_reward": 0.0,
        "correctness_trial_reward": 0.0,
        "correctness_shaping_raw_reward": 0.0,
        "correctness_primary_symptom": None,
    }
    if not isinstance(report, dict):
        return result

    trials = report.get("trials") or []
    shape_scores = []
    structure_scores = []
    value_scores = []
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        shape_score = _correctness_shape_score(trial.get("structure"))
        if shape_score is not None:
            shape_scores.append(shape_score)
        structure_score = _correctness_structure_score(trial.get("structure"))
        if structure_score is not None:
            structure_scores.append(structure_score)
        value_score = _correctness_value_trial_score(trial.get("value"))
        if value_score is not None:
            value_scores.append(value_score)

    shape_score = min(shape_scores) if shape_scores else 0.0
    contract_score = min(structure_scores) if structure_scores else 0.0
    trials_requested = max(int(report.get("trials_requested") or 0), 1)
    value_score = sum(value_scores) / trials_requested
    trial_score = _clamp_unit(report.get("trial_pass_ratio"))

    if mode == "shape_only":
        shape_weight = max(
            _coerce_finite_float(getattr(config, "shape_weight", 0.20), 0.20),
            0.0,
        )
        shape_reward = shape_score * shape_weight
        result.update(
            {
                "correctness_shape_score": _clamp_unit(shape_score),
                "correctness_shape_reward": shape_reward,
                "correctness_shaping_score": _clamp_unit(shape_score),
                "correctness_shaping_raw_reward": shape_reward,
                "correctness_primary_symptom": report.get("primary_symptom"),
            }
        )
        return result

    contract_weight = max(
        _coerce_finite_float(getattr(config, "contract_weight", 0.20), 0.20),
        0.0,
    )
    value_weight = max(
        _coerce_finite_float(getattr(config, "value_weight", 0.35), 0.35),
        0.0,
    )
    trial_weight = max(
        _coerce_finite_float(getattr(config, "trial_weight", 0.15), 0.15),
        0.0,
    )
    weight_sum = contract_weight + value_weight + trial_weight
    contract_reward = contract_score * contract_weight
    value_reward = value_score * value_weight
    trial_reward = trial_score * trial_weight
    raw_reward = contract_reward + value_reward + trial_reward
    shaping_score = raw_reward / weight_sum if weight_sum > 0.0 else 0.0
    result.update(
        {
            "correctness_contract_score": _clamp_unit(contract_score),
            "correctness_value_score": _clamp_unit(value_score),
            "correctness_trial_score": trial_score,
            "correctness_shaping_score": _clamp_unit(shaping_score),
            "correctness_contract_reward": contract_reward,
            "correctness_value_reward": value_reward,
            "correctness_trial_reward": trial_reward,
            "correctness_shaping_raw_reward": raw_reward,
            "correctness_primary_symptom": report.get("primary_symptom"),
        }
    )
    return result


def _stage_correctness_metrics(metadata: Dict[str, Any], config: Any) -> Dict[str, Any]:
    """Reduce the online StageSpec report to bounded, training-safe scalars."""
    enabled = bool(getattr(config, "enable", False))
    configured_mode = str(getattr(config, "mode", "shadow")).strip().lower()
    if configured_mode not in {"shadow", "active"}:
        configured_mode = "shadow"
    try:
        min_trials = max(int(getattr(config, "min_trials", 2)), 1)
    except (TypeError, ValueError):
        min_trials = 2
    try:
        max_ambiguity_count = max(int(getattr(config, "max_ambiguity_count", 0)), 0)
    except (TypeError, ValueError):
        max_ambiguity_count = 0
    max_partial_reward = max(
        _coerce_finite_float(getattr(config, "max_partial_reward", 0.20), 0.20),
        0.0,
    )
    require_reward_eligible = bool(getattr(config, "require_reward_eligible", True))
    require_complete_trials = bool(getattr(config, "require_complete_trials", True))
    require_online_spec = bool(getattr(config, "require_online_spec", True))

    report = metadata.get("stage_validation")
    result: Dict[str, Any] = {
        "stage_correctness_enabled": enabled,
        "stage_correctness_mode": configured_mode,
        "stage_validation_present": isinstance(report, dict),
        "stage_validation_supported": False,
        "stage_validation_reward_eligible": False,
        "stage_validation_complete": False,
        "stage_validation_activation_ready": False,
        "stage_validation_rejection_reason": None,
        "stage_trials_requested": 0,
        "stage_trials_completed": 0,
        "stage_trial_completion_ratio": 0.0,
        "stage_observable_count": 0,
        "stage_valid_count": 0,
        "stage_progress": 0.0,
        "stage_ambiguity_count": 0,
        "stage_first_failed_stage": None,
        "stage_correctness_raw_reward": 0.0,
        "stage_correctness_max_reward": max_partial_reward,
        "stage_correctness_eligible": False,
        "stage_correctness_applied": False,
        "stage_correctness_reward": 0.0,
    }
    if not isinstance(report, dict):
        result["stage_validation_rejection_reason"] = "missing_report"
        return result

    try:
        trials_requested = max(int(report.get("trials_requested") or 0), 0)
        trials_completed = max(int(report.get("trials_completed") or 0), 0)
    except (TypeError, ValueError):
        trials_requested = 0
        trials_completed = 0
    report_supported = report.get("supported") is True
    report_reward_eligible = report.get("reward_eligible") is True
    result.update(
        {
            "stage_validation_supported": report_supported,
            "stage_validation_reward_eligible": report_reward_eligible,
            "stage_trials_requested": trials_requested,
            "stage_trials_completed": trials_completed,
            "stage_trial_completion_ratio": (
                min(trials_completed / trials_requested, 1.0)
                if trials_requested > 0
                else 0.0
            ),
        }
    )

    completed_trials = [
        trial
        for trial in report.get("trials") or []
        if isinstance(trial, dict)
        and trial.get("supported") is True
        and trial.get("status") == "completed"
    ]
    trial_summaries = []
    report_complete = True
    rejection_reason = None
    total_ambiguities = 0

    if report.get("schema_version") != 1:
        report_complete = False
        rejection_reason = "unsupported_schema"
    elif require_online_spec and (
        report.get("generated_online") is not True
        or report.get("hidden_probe_indices") is not True
        or report.get("raw_intermediate_values_exported") is not False
    ):
        report_complete = False
        rejection_reason = "untrusted_stage_source"
    elif not report_supported:
        report_complete = False
        rejection_reason = "unsupported_report"
    elif trials_completed < min_trials or len(completed_trials) < min_trials:
        report_complete = False
        rejection_reason = "insufficient_trials"
    elif require_complete_trials and (
        trials_requested < min_trials
        or trials_completed != trials_requested
        or len(completed_trials) != trials_requested
    ):
        report_complete = False
        rejection_reason = "incomplete_trials"
    elif min_trials > 1 and report.get("fresh_input_values_changed") is not True:
        report_complete = False
        rejection_reason = "inputs_not_fresh"
    for trial in completed_trials:
        stage_spec = trial.get("stage_spec")
        comparison = trial.get("comparison")
        candidate_trace = trial.get("candidate_trace")
        if not (
            isinstance(stage_spec, dict)
            and isinstance(comparison, dict)
            and isinstance(candidate_trace, dict)
        ):
            report_complete = False
            rejection_reason = rejection_reason or "malformed_trial"
            continue
        stages = stage_spec.get("stages")
        stage_results = comparison.get("stage_results")
        ambiguities = comparison.get("ambiguous_matches") or []
        if not isinstance(stages, list) or not isinstance(stage_results, list):
            report_complete = False
            rejection_reason = rejection_reason or "malformed_trial"
            continue
        # A legacy "direct" match can be a read-only launch argument. Never
        # use such reports for partial reward, even during a rolling upgrade.
        if comparison.get("match_method") != "sampled_write_v3":
            report_complete = False
            rejection_reason = rejection_reason or "missing_write_evidence"
            continue
        if (
            stage_spec.get("liveness_supported") is not True
            or stage_spec.get("final_output_mapped") is not True
            or stage_spec.get("truncated") is True
            or candidate_trace.get("truncated") is True
        ):
            report_complete = False
            rejection_reason = rejection_reason or "incomplete_stage_trace"

        total_ambiguities += len(ambiguities)
        result_by_stage = {
            item.get("stage_id"): item
            for item in stage_results
            if isinstance(item, dict) and item.get("stage_id") is not None
        }
        evidence_by_output = {
            (match.get("stage_id"), match.get("reference_output_id")): match.get("evidence")
            for match in comparison.get("matches") or []
            if isinstance(match, dict) and match.get("value_match") is True
        }
        valid_stage_ids = set()
        observable_count = 0
        valid_count = 0
        first_failed_stage = None
        ordered_stages = sorted(
            (stage for stage in stages if isinstance(stage, dict)),
            key=lambda stage: _coerce_finite_float(stage.get("ordinal"), 0.0),
        )
        known_stage_ids = {
            stage.get("id") for stage in ordered_stages if stage.get("id") is not None
        }
        if len(known_stage_ids) != len(ordered_stages):
            report_complete = False
            rejection_reason = rejection_reason or "invalid_stage_ids"
        if not ordered_stages:
            report_complete = False
            rejection_reason = rejection_reason or "no_observable_stages"
        for stage in ordered_stages:
            stage_id = stage.get("id")
            dependencies = stage.get("dependencies") or []
            if not isinstance(dependencies, (list, tuple)) or any(
                dependency not in known_stage_ids for dependency in dependencies
            ):
                report_complete = False
                rejection_reason = rejection_reason or "invalid_stage_dependencies"
                dependencies = []
            stage_result = result_by_stage.get(stage_id) or {}
            library = stage_result.get("library_stage")
            neutral = stage.get("credit_neutral")
            outputs = stage.get("outputs") or []
            if (
                not isinstance(library, bool) or not outputs
                or stage_result.get("op") != stage.get("op")
                or not isinstance(neutral, bool)
                or stage_result.get("credit_neutral") is not neutral
                or neutral != (stage_result.get("status") == "credit_neutral")
                or (neutral and library)
            ):
                report_complete = False
                rejection_reason = rejection_reason or "missing_write_evidence"
                continue
            # An identity carries its parents' evidence, never its own. In
            # particular it cannot bridge a missing material dependency.
            dependencies_valid = all(
                dependency in valid_stage_ids for dependency in dependencies
            )
            if neutral:
                if dependencies_valid:
                    valid_stage_ids.add(stage_id)
                continue
            # A read-only fallback for an eligible stage stays in the denominator.
            observable_count += int(not library)
            evidence = {
                evidence_by_output.get((stage_id, output["id"]))
                for output in outputs
                if isinstance(output, dict) and output.get("live") is True and output.get("id")
            }
            matched = (
                stage_result.get("status") in {"direct_custom_match", "dependency_match"}
                and bool(evidence)
                and evidence <= {"triton_sampled_write", "triton_dependency_only"}
            )
            if stage_id is not None and matched and dependencies_valid:
                valid_stage_ids.add(stage_id)
                if (
                    not library and stage_result["status"] == "direct_custom_match"
                    and evidence == {"triton_sampled_write"}
                ):
                    valid_count += 1
            elif first_failed_stage is None:
                first_failed_stage = stage_id

        progress = valid_count / observable_count if observable_count else 0.0
        trial_summaries.append(
            {
                "observable_count": observable_count,
                "valid_count": valid_count,
                "progress": progress,
                "first_failed_stage": first_failed_stage,
            }
        )

    if total_ambiguities > max_ambiguity_count:
        report_complete = False
        rejection_reason = rejection_reason or "ambiguous_alignment"

    if trial_summaries:
        worst_trial = min(trial_summaries, key=lambda item: item["progress"])
        stage_progress = _clamp_unit(worst_trial["progress"])
        result.update(
            {
                "stage_observable_count": worst_trial["observable_count"],
                "stage_valid_count": worst_trial["valid_count"],
                "stage_progress": stage_progress,
                "stage_first_failed_stage": worst_trial["first_failed_stage"],
                "stage_correctness_raw_reward": (max_partial_reward * stage_progress),
            }
        )
    result["stage_ambiguity_count"] = total_ambiguities
    result["stage_validation_complete"] = report_complete
    activation_ready = bool(
        report_complete
        and (
            not require_reward_eligible
            or (
                configured_mode == "active"
                and report.get("mode") == "active"
                and report_reward_eligible
            )
        )
    )
    result["stage_validation_activation_ready"] = activation_ready
    if report_complete and not activation_ready and configured_mode == "active":
        rejection_reason = "shadow_only"
    result["stage_validation_rejection_reason"] = rejection_reason
    return result


def _coerce_ncu_metrics(metrics: Any) -> Optional[List[str]]:
    if metrics is None or metrics == "":
        return None
    if isinstance(metrics, str):
        try:
            parsed = json.loads(metrics)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass
        return [item.strip() for item in metrics.split(",") if item.strip()]
    if isinstance(metrics, (list, tuple)):
        return [str(item).strip() for item in metrics if str(item).strip()]
    return None


def _extract_ncu_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    metadata = result.get("metadata") if isinstance(result, dict) else None
    if isinstance(metadata, dict):
        ncu_payload = metadata.get("ncu")
        if isinstance(ncu_payload, dict):
            fields["ncu"] = ncu_payload
        for key, value in metadata.items():
            if str(key).startswith("ncu_"):
                fields[key] = value
    for key, value in (result or {}).items():
        if str(key).startswith("ncu_"):
            fields[key] = value
    return fields


@ray.remote
class _HybridHttpWorker:
    def __init__(
        self,
        server_url: str,
        rate_limit: int,
        default_timeout: int,
        acquire_timeout: int,
    ) -> None:
        self.server_url = server_url
        # print(f"[DEBUG] Default timeout: {default_timeout}")
        self.default_timeout = int(default_timeout)
        self.acquire_timeout = int(acquire_timeout)
        self._limits = httpx.Limits(
            max_keepalive_connections=64, max_connections=128, keepalive_expiry=30.0
        )
        self._client = httpx.Client(
            timeout=httpx.Timeout(
                connect=10.0, read=self.default_timeout, write=10.0, pool=5.0
            ),
            limits=self._limits,
            headers={"Content-Type": "application/json"},
        )
        self._rate_limit_worker = TokenBucketWorker.options(
            name="rate-limiter", get_if_exists=True
        ).remote(rate_limit)

    def _backoff(self, attempt: int, base: int = 2, cap: int = 30) -> float:
        return min(base**attempt, cap)

    def get_token_in_use(self) -> int:
        try:
            return ray.get(self._rate_limit_worker.get_current_count.remote())
        except Exception:
            return -1

    def submit_and_poll(
        self, task_data: Dict[str, Any], client_timeout: int, max_retries: Optional[int]
    ) -> Dict[str, Any]:
        """Submit task and poll for results.

        Args:
            task_data: Task payload including server-side timeout in task_data["timeout"]
            client_timeout: Client-side total timeout including queue wait + execution time
            max_retries: Max retry attempts for submission failures
        """
        start_ts = time.time()
        # Rate-limit only during submission; polling does not consume tokens.
        try:
            # Submit with limited retries: 429/503/timeout/connect errors.
            attempt = 0
            unlimited = max_retries is None or max_retries == -1
            while unlimited or attempt < (max_retries or 0):
                try:
                    # Acquire token with timeout.
                    acquire_ref = self._rate_limit_worker.acquire.remote()
                    ready, _ = ray.wait([acquire_ref], timeout=self.acquire_timeout)
                    if not ready:
                        try:
                            curr = ray.get(
                                self._rate_limit_worker.get_current_count.remote()
                            )
                        except Exception:
                            curr = -1
                        print(f"[HybridWorker] acquire timeout tokens_in_use={curr}")
                        return {
                            "status": "failed",
                            "error_message": "rate limiter acquire timeout",
                        }
                    # Log once on first attempt to help debug "server did not receive request".
                    if attempt == 0:
                        print(
                            f"[HybridWorker] POST /evaluate task_id={task_data.get('task_id', '')} url={self.server_url}"
                        )
                    resp = self._client.post(
                        f"{self.server_url}/evaluate", json=task_data
                    )
                    # Log status code to help diagnose non-200 responses.
                    try:
                        print(
                            f"[HybridWorker] POST /evaluate resp={resp.status_code} task_id={task_data.get('task_id', '')}"
                        )
                    except Exception:
                        pass
                    # Release token immediately after submission.
                    try:
                        self._rate_limit_worker.release.remote()
                    except Exception:
                        pass
                    if resp.status_code == 200:
                        break
                    if resp.status_code in (429, 503):
                        time.sleep(
                            self._backoff(
                                attempt, base=2 if resp.status_code == 429 else 5
                            )
                        )
                        attempt += 1
                        continue
                    resp.raise_for_status()
                except (httpx.TimeoutException, httpx.ConnectError) as e:
                    try:
                        self._rate_limit_worker.release.remote()
                    except Exception:
                        pass
                    if unlimited or attempt < (max_retries or 0) - 1:
                        time.sleep(self._backoff(attempt))
                        attempt += 1
                        continue
                    return {"status": "failed", "error_message": str(e)}
                except Exception as e:
                    try:
                        self._rate_limit_worker.release.remote()
                    except Exception:
                        pass
                    return {"status": "failed", "error_message": str(e)}

            # Poll status at a fixed 1s interval.
            task_id = task_data.get("task_id", "")
            last_status = None
            while time.time() - start_ts < client_timeout:
                try:
                    s = self._client.get(f"{self.server_url}/status/{task_id}")
                    if s.status_code == 200:
                        data = s.json()
                        status = data.get("status", "unknown")
                        if status != last_status:
                            last_status = status
                            try:
                                print(
                                    f"[HybridWorker] STATUS task_id={task_id} -> {status}"
                                )
                            except Exception:
                                pass
                        if status in ("completed", "failed", "timeout", "cancelled"):
                            if status == "completed":
                                r = self._client.get(
                                    f"{self.server_url}/results/{task_id}"
                                )
                                if r.status_code == 200:
                                    result = r.json()
                                    result["status"] = status
                                    return result
                                return {
                                    "status": status,
                                    "error_message": f"Failed to fetch results: HTTP {r.status_code}",
                                }
                            return {
                                "status": status,
                                "error_message": data.get(
                                    "error_message", f"Task {status}"
                                ),
                            }
                except Exception:
                    pass
                time.sleep(1.0)

            return {
                "status": "timeout",
                "error_message": f"Task timeout after {client_timeout}s (client-side)",
            }
        finally:
            # No need to release here (already released during submission).
            pass


class KernelRewardClient:
    def __init__(self, *, reward_config: Any) -> None:
        # Allow passing a wrapper config object.
        if hasattr(reward_config, "reward_model"):
            reward_config = reward_config.reward_model

        # Read required fields from reward_config.
        self.server_url = str(reward_config.server_url)
        self.timeout = float(reward_config.timeout)
        # task_timeout_in_client: client-side timeout including queue wait (should >= task_timeout)
        self.task_timeout_in_client = int(
            getattr(reward_config, "task_timeout_in_client", self.timeout)
        )
        self.max_retries = reward_config.max_retries
        self.rate_limit = int(reward_config.rate_limit)
        if self.rate_limit <= 0:
            self.rate_limit = 1
        # Use max_concurrent as worker concurrency.
        self.num_workers = int(reward_config.max_concurrent)
        self.task_counter = 0
        self.acquire_timeout = int(reward_config.acquire_timeout)

        # Reward policy (aligned with KernelRewardClient); use defaults if not set.
        self.reward_config = reward_config

        # Ray worker (persistent httpx.Client + global token bucket).
        self._worker = _HybridHttpWorker.options(
            max_concurrency=self.num_workers
        ).remote(
            self.server_url, self.rate_limit, int(self.timeout), self.acquire_timeout
        )
        # Keep a separate token bucket handle for heartbeat water-level checks.
        self._rate_limit_worker = TokenBucketWorker.options(
            name="rate-limiter", get_if_exists=True
        ).remote(self.rate_limit)

        # Reward function weights and parameters.
        self.reward_func_name = reward_config.reward_func_name
        self.init_correct_weight = float(reward_config.init_correct_weight)
        self.init_performance_weight = float(reward_config.init_performance_weight)
        self.speedup_eps = float(reward_config.speedup_eps)
        self.penalty_score = float(reward_config.reward_policy.penalties.penalty_score)
        self.speedup_reward_upper_bound = float(
            reward_config.speedup_reward_upper_bound
        )
        self.speedup_reward_lower_bound = float(
            reward_config.speedup_reward_lower_bound
        )

    def _get_reward_func(self):
        """Select reward function based on config; default to calculate_reward_like_kernel."""
        try:
            func = getattr(self, str(self.reward_func_name), None)
            if callable(func):
                return func
        except Exception:
            pass
        try:
            print(
                f"[HybridClient] invalid reward_func_name={self.reward_func_name}, fallback to calculate_reward_like_kernel"
            )
        except Exception:
            pass
        return self.calculate_reward_like_kernel

    def _next_task_id(self, prefix: str) -> str:
        try:
            self.task_counter += 1
        except Exception:
            # Fallback: still guarantee uniqueness.
            self.task_counter = int(time.time() * 1000) % 1000000
        return f"{prefix}_{self.task_counter:06d}_{uuid4().hex[:8]}"

    def _preflight_validate(
        self, reference_code: str, kernel_code: str, entry_point: str
    ) -> Tuple[bool, str]:
        """Minimal preflight: verify entry point exists to avoid meaningless requests."""
        try:
            ref_required = f"class {entry_point}"
            ker_required = f"class {entry_point}New"
            ref_ok = ref_required in (reference_code or "")
            ker_ok = ker_required in (kernel_code or "")
            if ref_ok and ker_ok:
                return True, ""
            missing = []
            if not ref_ok:
                missing.append(ref_required)
            if not ker_ok:
                missing.append(ker_required)
            return False, ", ".join(missing)
        except Exception as e:
            logger.debug(f"preflight skipped due to error: {e}")
            return True, ""

    def calculate_reward_like_kernel(self, result: Dict[str, Any]) -> Dict[str, Any]:
        if result.get("status") != "completed":
            error_message = result.get("error_message", "Task failed")
            if error_message == "Task failed":
                error_message = result.get("error", "Task failed")
            print(
                f"[HybridClient] calculate_reward_like_kernel error_message: {error_message}"
            )
            print(f"[HybridClient] Task failed result: {result}")
            return {
                "reward": -1.0,
                "speedup": 0.0,
                "success": False,
                "correctness": False,
                "compiled": False,
                "error": error_message,
            }
        # Server returned a decoy kernel; force -1 and carry the marker.
        if result.get("decoy_kernel", False):
            try:
                print("[HybridClient] decoy_kernel detected; forcing reward -1")
            except Exception:
                pass
            return {
                "reward": -1.0,
                "speedup": 0.0,
                "success": False,
                "correctness": False,
                "compiled": False,
                "decoy_kernel": True,
                "error": "Reward hacking: Decoy kernel detected",
                "score": -1.0,
            }
        correctness = result.get("correctness", False)
        speedup = result.get("speedup", 0.0)
        compiled = result.get("compiled", False)

        penalties = self.reward_config.reward_policy.penalties
        compilation_fail_penalty = float(penalties.get("compilation_fail", -0.5))
        correctness_fail_penalty = float(penalties.get("correctness_fail", -0.3))
        perf_degrade_penalty = float(penalties.get("perf_degrade", -0.1))

        if not compiled:
            reward = compilation_fail_penalty
        elif not correctness:
            reward = correctness_fail_penalty
        else:
            if speedup >= 3.0:
                reward = 1.0
            elif speedup >= 2.0:
                reward = 0.8
            elif speedup >= 1.5:
                reward = 0.6
            elif speedup >= 1.2:
                reward = 0.4
            elif speedup >= 1.0:
                reward = 0.2
            else:
                reward = perf_degrade_penalty
        return {
            "reward": reward,
            "speedup": speedup,
            "success": compiled and correctness,
            "correctness": correctness,
            "compiled": compiled,
            "score": reward,
        }

    def compute_coverage_reward(self, result: Dict[str, Any]) -> Dict[str, Any]:
        # Some server versions put coverage fields in metadata, possibly with plural names; normalize here.
        metadata = result.get("metadata") or {}

        def _get_field(*keys: str, default: int = 0) -> int:
            for k in keys:
                if k in metadata:
                    return metadata.get(k) or default
                if k in result:
                    return result.get(k) or default
            return default

        num_custom_kernel = _get_field("num_custom_kernels", "num_custom_kernel")
        num_total_kernels = _get_field(
            "num_total_kernels", "num_total_kernel", "num_total_kernels"
        )
        custom_kernel_cuda_time_in_profiling_us = _get_field(
            "custom_kernel_cuda_time_in_profiling_us"
        )
        total_kernel_run_time_in_profiling_us = _get_field(
            "total_kernel_run_time_in_profiling_us"
        )

        # Only log keys once when all fields are missing to aid debugging.
        if (
            not num_custom_kernel
            and not num_total_kernels
            and "num_custom_kernel" not in result
            and "num_total_kernels" not in result
            and "num_custom_kernels" not in metadata
            and "num_total_kernels" not in metadata
        ):
            try:
                print(
                    f"[HybridClient] coverage fields missing, fallback to 0: keys={list(result.keys())}"
                )
            except Exception:
                pass

        num_coverage = 0
        if num_total_kernels > 0:
            num_coverage = num_custom_kernel / num_total_kernels

        time_coverage = 0
        if total_kernel_run_time_in_profiling_us > 0:
            time_coverage = (
                custom_kernel_cuda_time_in_profiling_us
                / total_kernel_run_time_in_profiling_us
            )

        if self.reward_config.coverage_reward.reward_type == "time_coverage":
            coverage = time_coverage
        elif self.reward_config.coverage_reward.reward_type == "number_coverage":
            coverage = num_coverage
        else:
            raise ValueError(
                f"Invalid reward type: {self.reward_config.coverage_reward.reward_type}"
            )

        return {
            "coverage": coverage,
            "num_custom_kernel": num_custom_kernel,
            "num_total_kernels": num_total_kernels,
            "custom_kernel_cuda_time_in_profiling_us": custom_kernel_cuda_time_in_profiling_us,
            "total_kernel_run_time_in_profiling_us": total_kernel_run_time_in_profiling_us,
        }

    def calculate_reward_weighted(self, result: Dict[str, Any]) -> Dict[str, Any]:
        penalty_score = self.penalty_score

        if result.get("status") != "completed":
            error_message = result.get("error_message", "Task failed")
            if error_message == "Task failed":
                error_message = result.get("error", "Task failed")
            print(
                f"[HybridClient] calculate_reward_like_kernel error_message: {error_message}"
            )
            print(f"[HybridClient] Task failed result: {result}")

            return_result = {
                "reward": penalty_score,
                "speedup": 0.0,
                "success": False,
                "correctness": False,
                "compiled": False,
                "error": error_message,
            }

            for key in result.keys():
                if key not in return_result:
                    return_result[key] = result[key]

            return return_result
        # Server returned a decoy kernel; force penalty and carry the marker.
        # TODO Temporary disable decoy kernel detection
        if result.get("decoy_kernel", False):
            try:
                print("[HybridClient] decoy_kernel detected; forcing reward -1")
            except Exception:
                pass
            return {
                "reward": penalty_score,
                "speedup": 0.0,
                "success": False,
                "correctness": False,
                "compiled": False,
                "decoy_kernel": True,
                "error": "Reward hacking: Decoy kernel detected",
                "score": penalty_score,
            }
        correctness = result.get("correctness", False)
        speedup = result.get("speedup", 0.0)
        compiled = result.get("compiled", False)
        # In fact, profiling is always None here since it is actually inside metadata
        profiling = result.get("profiling", None)

        if speedup is None:
            speedup = 0.0

        is_speedup_positive = speedup >= (
            1 + self.speedup_eps
        )  # ignore too small speedup

        reward = (
            self.init_correct_weight * correctness
            + self.init_performance_weight * is_speedup_positive
        )

        num_custom_kernel = 0
        num_total_kernels = 0
        custom_kernel_cuda_time_in_profiling_us = 0
        total_kernel_run_time_in_profiling_us = 0
        # if self.reward_config.coverage_reward.enable and correctness:
        final_reward = reward
        if correctness:
            coverage_dict = self.compute_coverage_reward(result)
            coverage = coverage_dict["coverage"]
            num_custom_kernel = coverage_dict["num_custom_kernel"]
            num_total_kernels = coverage_dict["num_total_kernels"]
            custom_kernel_cuda_time_in_profiling_us = coverage_dict[
                "custom_kernel_cuda_time_in_profiling_us"
            ]
            total_kernel_run_time_in_profiling_us = coverage_dict[
                "total_kernel_run_time_in_profiling_us"
            ]
            print(f"[DEBUG] coverage: {coverage}")
            print(f"[DEBUG] num_custom_kernel: {num_custom_kernel}")
            print(f"[DEBUG] num_total_kernels: {num_total_kernels}")
            print(
                f"[DEBUG] custom_kernel_cuda_time_in_profiling_us: {custom_kernel_cuda_time_in_profiling_us}"
            )
            print(
                f"[DEBUG] total_kernel_run_time_in_profiling_us: {total_kernel_run_time_in_profiling_us}"
            )
            if self.reward_config.coverage_reward.enable:
                final_reward += self.reward_config.coverage_reward.weight * coverage

        return {
            "reward": final_reward,
            "speedup": speedup,
            "success": compiled and correctness,
            "correctness": correctness,
            "compiled": compiled,
            "score": final_reward,
            "profiling": profiling,
            "num_custom_kernel": num_custom_kernel,
            "num_total_kernels": num_total_kernels,
            "custom_kernel_cuda_time_in_profiling_us": custom_kernel_cuda_time_in_profiling_us,
            "total_kernel_run_time_in_profiling_us": total_kernel_run_time_in_profiling_us,
        }

    def calculate_reward_speedup(self, result: Dict[str, Any]) -> Dict[str, Any]:
        penalty_score = self.penalty_score

        if result.get("status") != "completed":
            error_message = result.get("error_message", "Task failed")
            if error_message == "Task failed":
                error_message = result.get("error", "Task failed")
            print(
                f"[HybridClient] calculate_reward_like_kernel error_message: {error_message}"
            )
            print(f"[HybridClient] Task failed result: {result}")

            return_result = {
                "reward": penalty_score,
                "speedup": 0.0,
                "success": False,
                "correctness": False,
                "compiled": False,
                "error": error_message,
            }

            for key in result.keys():
                if key not in return_result:
                    return_result[key] = result[key]

            return return_result
        # Server returned a decoy kernel; force penalty and carry the marker.
        # TODO Temporary disable decoy kernel detection
        if result.get("decoy_kernel", False):
            try:
                print("[HybridClient] decoy_kernel detected; forcing reward -1")
            except Exception:
                pass
            return {
                "reward": penalty_score,
                "speedup": 0.0,
                "success": False,
                "correctness": False,
                "compiled": False,
                "decoy_kernel": True,
                "error": "Reward hacking: Decoy kernel detected",
                "score": penalty_score,
            }
        correctness = result.get("correctness", False)
        speedup = result.get("speedup", 0.0)
        compiled = result.get("compiled", False)
        # In fact, profiling is always None here since it is actually inside metadata
        profiling = result.get("profiling", None)

        if speedup is None:
            speedup = 0.0

        # is_speedup_positive = speedup >= (1 + self.speedup_eps) # ignore too small speedup

        reward_speedup = speedup
        if speedup > self.speedup_reward_upper_bound:
            reward_speedup = self.speedup_reward_upper_bound

        if reward_speedup < self.speedup_reward_lower_bound:
            reward_speedup = 0.0

        reward = (
            self.init_correct_weight * correctness
            + self.init_performance_weight * reward_speedup
        )

        num_custom_kernel = 0
        num_total_kernels = 0
        custom_kernel_cuda_time_in_profiling_us = 0
        total_kernel_run_time_in_profiling_us = 0

        # if self.reward_config.coverage_reward.enable and correctness:
        final_reward = reward
        if correctness:
            coverage_dict = self.compute_coverage_reward(result)
            coverage = coverage_dict["coverage"]
            num_custom_kernel = coverage_dict["num_custom_kernel"]
            num_total_kernels = coverage_dict["num_total_kernels"]
            custom_kernel_cuda_time_in_profiling_us = coverage_dict[
                "custom_kernel_cuda_time_in_profiling_us"
            ]
            total_kernel_run_time_in_profiling_us = coverage_dict[
                "total_kernel_run_time_in_profiling_us"
            ]

            print(f"[DEBUG] coverage: {coverage}")
            print(f"[DEBUG] num_custom_kernel: {num_custom_kernel}")
            print(f"[DEBUG] num_total_kernels: {num_total_kernels}")
            print(
                f"[DEBUG] custom_kernel_cuda_time_in_profiling_us: {custom_kernel_cuda_time_in_profiling_us}"
            )
            print(
                f"[DEBUG] total_kernel_run_time_in_profiling_us: {total_kernel_run_time_in_profiling_us}"
            )

            if self.reward_config.coverage_reward.enable:
                final_reward += self.reward_config.coverage_reward.weight * coverage

        return {
            "reward": final_reward,
            "speedup": speedup,
            "success": compiled and correctness,
            "correctness": correctness,
            "compiled": compiled,
            "score": final_reward,
            "profiling": profiling,
            "num_custom_kernel": num_custom_kernel,
            "num_total_kernels": num_total_kernels,
            "custom_kernel_cuda_time_in_profiling_us": custom_kernel_cuda_time_in_profiling_us,
            "total_kernel_run_time_in_profiling_us": total_kernel_run_time_in_profiling_us,
        }

    def calculate_reward_speedup_penalty(
        self, result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """calculate_reward_speedup with failure penalties actually wired in.

        Tiers: infra failure (status != completed) keeps penalty_score (not the
        model's fault); decoy -> decoy_penalty; compile fail -> compilation_fail;
        runs-but-wrong -> correctness_fail (also blocks any wrong-but-fast
        positive reward); correct -> unchanged speedup formula.
        """
        penalties = self.reward_config.reward_policy.penalties
        compilation_fail_penalty = float(penalties.get("compilation_fail", -0.5))
        correctness_fail_penalty = float(penalties.get("correctness_fail", -0.3))
        decoy_penalty = float(penalties.get("decoy_penalty", -1.0))

        base = self.calculate_reward_speedup(result)
        if result.get("status") != "completed":
            return base
        if base.get("decoy_kernel", False):
            override = decoy_penalty
        elif not base.get("compiled", False):
            override = compilation_fail_penalty
        elif not base.get("correctness", False):
            override = correctness_fail_penalty
        else:
            return base
        base["reward"] = override
        base["score"] = override
        return base

    def calculate_reward_turn1_quality(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Reward first-turn kernel quality without using latency or speedup."""
        reward_config = getattr(self, "reward_config", None)
        runnable_wrong_reward = float(
            getattr(
                reward_config,
                "turn1_runnable_wrong_reward",
                0.4,
            )
        )
        compiled_runtime_failure_reward = float(
            getattr(
                reward_config,
                "turn1_compiled_runtime_failure_reward",
                0.15,
            )
        )
        metadata = result.get("metadata") or {}
        error_code = result.get("error_code") or metadata.get("error_code")
        error_code_name = str(getattr(error_code, "value", error_code) or "").upper()
        if "." in error_code_name:
            error_code_name = error_code_name.rsplit(".", 1)[-1]

        status = str(result.get("status", "unknown")).lower()
        error_message = str(result.get("error_message") or result.get("error") or "")
        compiled = bool(result.get("compiled", False))
        correctness = bool(result.get("correctness", False))
        decoy_kernel = bool(result.get("decoy_kernel", False))
        audit_decoy = bool(
            result.get("audit_decoy", metadata.get("audit_decoy", False))
        )
        audit_decoy_reward = float(
            getattr(
                reward_config,
                "turn1_audit_decoy_reward",
                -1.0,
            )
        )

        semantic_reward_config = getattr(
            reward_config,
            "turn1_semantic_coverage_reward",
            None,
        )
        correctness_shaping_config = getattr(
            reward_config,
            "turn1_correctness_shaping_reward",
            None,
        )
        stage_correctness_config = getattr(
            reward_config,
            "turn1_stage_correctness_reward",
            None,
        )
        correctness_shaping = _correctness_shaping_metrics(
            metadata,
            correctness_shaping_config,
        )
        stage_correctness = _stage_correctness_metrics(
            metadata,
            stage_correctness_config,
        )
        stage_correctness_active = bool(
            stage_correctness["stage_correctness_enabled"]
            and stage_correctness["stage_correctness_mode"] == "active"
        )
        stage_correctness_require_coverage = bool(
            getattr(stage_correctness_config, "require_coverage_gate", True)
        )
        stage_correctness_require_causal = bool(
            getattr(stage_correctness_config, "require_causal_audit", True)
        )
        stage_correctness_require_no_fallback = bool(
            getattr(stage_correctness_config, "require_no_fallback", True)
        )
        correctness_shaping_enabled = correctness_shaping["correctness_shaping_enabled"]
        correctness_shaping_max_reward = max(
            0.0,
            _coerce_finite_float(
                getattr(correctness_shaping_config, "max_partial_reward", 0.70),
                0.70,
            ),
        )
        correctness_shaping_require_coverage = bool(
            getattr(correctness_shaping_config, "require_coverage_gate", True)
        )
        semantic_reward_enabled = bool(getattr(semantic_reward_config, "enable", False))
        soften_coverage_only_decoy = bool(
            getattr(
                semantic_reward_config,
                "soften_coverage_only_decoy",
                False,
            )
        )
        reward_runnable_with_coverage = bool(
            getattr(
                semantic_reward_config,
                "reward_runnable_with_coverage",
                False,
            )
        )
        coverage_base = _coerce_finite_float(
            getattr(semantic_reward_config, "coverage_base", 0.0),
            0.0,
        )
        correctness_bonus = _coerce_finite_float(
            getattr(semantic_reward_config, "correctness_bonus", 0.0),
            0.0,
        )
        correctness_base = _coerce_finite_float(
            getattr(semantic_reward_config, "correctness_base", 0.7),
            0.7,
        )
        coverage_weight = max(
            0.0,
            _coerce_finite_float(
                getattr(semantic_reward_config, "coverage_weight", 0.3),
                0.3,
            ),
        )
        fusion_weight = max(
            0.0,
            _coerce_finite_float(
                getattr(semantic_reward_config, "fusion_weight", 0.0),
                0.0,
            ),
        )
        coverage_floor = _coerce_finite_float(
            getattr(semantic_reward_config, "coverage_floor", 0.5),
            0.5,
        )
        coverage_target = max(
            coverage_floor + 1e-6,
            _coerce_finite_float(
                getattr(semantic_reward_config, "coverage_target", 0.9),
                0.9,
            ),
        )
        fusion_target_width = max(
            1.0,
            _coerce_finite_float(
                getattr(semantic_reward_config, "fusion_target_width", 3.0),
                3.0,
            ),
        )
        below_floor_reward = _coerce_finite_float(
            getattr(semantic_reward_config, "below_floor_reward", 0.0),
            0.0,
        )
        below_floor_reward_mode = (
            str(
                getattr(
                    semantic_reward_config,
                    "below_floor_reward_mode",
                    "constant",
                )
            )
            .strip()
            .lower()
        )
        below_floor_reward_max = max(
            0.0,
            _coerce_finite_float(
                getattr(semantic_reward_config, "below_floor_reward_max", 0.1),
                0.1,
            ),
        )
        below_floor_reward_power = max(
            1.0,
            _coerce_finite_float(
                getattr(semantic_reward_config, "below_floor_reward_power", 2.0),
                2.0,
            ),
        )
        missing_metadata_reward = _coerce_finite_float(
            getattr(semantic_reward_config, "missing_metadata_reward", 0.0),
            0.0,
        )
        max_semantic_reward = _coerce_finite_float(
            getattr(semantic_reward_config, "max_reward", 1.0),
            1.0,
        )

        semantic_coverage = metadata.get("triton_semantic_coverage")
        semantic_coverage_missing = semantic_reward_enabled and not isinstance(
            semantic_coverage,
            dict,
        )
        coverage_gate_passed = not semantic_reward_enabled
        op_coverage: Optional[float] = None
        byte_coverage: Optional[float] = None
        semantic_coverage_quality = 0.0
        semantic_coverage_ratio = 0.0
        covered_eligible_op_count = 0.0
        fusion_width_estimate = 0.0
        fusion_quality = 0.0
        fusion_width_source = "unavailable"

        if isinstance(semantic_coverage, dict):
            parsed_op_coverage = _coerce_finite_float(
                semantic_coverage.get("op_coverage"),
                float("nan"),
            )
            parsed_byte_coverage = _coerce_finite_float(
                semantic_coverage.get("byte_coverage"),
                float("nan"),
            )
            semantic_fields_present = math.isfinite(
                parsed_op_coverage
            ) and math.isfinite(parsed_byte_coverage)
            if semantic_fields_present:
                op_coverage = parsed_op_coverage
                byte_coverage = parsed_byte_coverage
                semantic_coverage_ratio = min(
                    max(op_coverage, 0.0),
                    max(byte_coverage, 0.0),
                    1.0,
                )
            elif semantic_reward_enabled:
                semantic_coverage_missing = True
            eligible_ops = max(
                0.0,
                _coerce_finite_float(
                    semantic_coverage.get("eligible_reference_op_count"),
                    0.0,
                ),
            )
            retained_ops = max(
                0.0,
                _coerce_finite_float(
                    semantic_coverage.get("retained_eligible_op_count"),
                    0.0,
                ),
            )
            covered_eligible_op_count = max(eligible_ops - retained_ops, 0.0)
            explicit_fusion_width = semantic_coverage.get(
                "fusion_width_estimate",
                semantic_coverage.get("fusion_width"),
            )
            if explicit_fusion_width is not None:
                fusion_width_estimate = max(
                    0.0,
                    _coerce_finite_float(explicit_fusion_width, 0.0),
                )
                fusion_width_source = "server"

            coverage_gate_passed = semantic_fields_present and (
                op_coverage >= coverage_floor and byte_coverage >= coverage_floor
            )
            if coverage_gate_passed:
                coverage_span = coverage_target - coverage_floor
                op_quality = min(
                    max((op_coverage - coverage_floor) / coverage_span, 0.0),
                    1.0,
                )
                byte_quality = min(
                    max((byte_coverage - coverage_floor) / coverage_span, 0.0),
                    1.0,
                )
                semantic_coverage_quality = min(op_quality, byte_quality)
                if fusion_target_width <= 1.0:
                    fusion_quality = float(fusion_width_estimate >= 1.0)
                else:
                    fusion_quality = min(
                        max(
                            (fusion_width_estimate - 1.0) / (fusion_target_width - 1.0),
                            0.0,
                        ),
                        1.0,
                    )

        decoy_reason = str(
            result.get("decoy_reason")
            or metadata.get("decoy_reason")
            or metadata.get("audit_decoy_reason")
            or ""
        )
        causal_check = metadata.get("triton_causal_check") or {}
        fallback_comparison = (metadata.get("triton_fallback_audit") or {}).get(
            "comparison"
        ) or {}
        coverage_only_decoy = bool(
            semantic_reward_enabled
            and soften_coverage_only_decoy
            and (correctness or reward_runnable_with_coverage)
            and decoy_reason == "insufficient_triton_semantic_coverage"
            and not semantic_coverage_missing
            and op_coverage is not None
            and byte_coverage is not None
            and metadata.get("triton_audit_complete") is True
            and causal_check.get("contributes") is True
            and fallback_comparison.get("full_reference_fallback_retained") is False
            and covered_eligible_op_count > 0.0
        )
        hard_decoy_kernel = decoy_kernel and not coverage_only_decoy
        hard_audit_decoy = audit_decoy and not coverage_only_decoy
        hard_decoy = hard_decoy_kernel or hard_audit_decoy

        runtime_error = (
            bool(metadata.get("runtime_error")) or error_code_name == "RUNTIME_ERROR"
        )
        runnable = compiled and not runtime_error
        # An intentionally skipped audit is a known candidate failure, not a
        # missing server result. Keep that candidate's zero/negative reward.
        audit_skipped_reason = metadata.get("triton_audit_skipped_reason")
        correctness_failure_stage = (metadata.get("correctness_report") or {}).get(
            "failure_stage"
        )
        semantic_coverage_missing_expected = bool(
            not correctness
            and audit_skipped_reason in {"output_contract", "runtime", "audit"}
            and audit_skipped_reason == correctness_failure_stage
        )

        format_failure_markers = (
            "missing class modelnew",
            "missing kernel",
            "syntaxerror",
            "invalid syntax",
            "unexpected indent",
            "expected an indented block",
        )
        format_failure = any(
            marker in error_message.lower() for marker in format_failure_markers
        )

        infra_markers = (
            "connecterror",
            "connection refused",
            "failed to fetch results",
            "500 internal server error",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway timeout",
            "rate limiter acquire timeout",
            "server disconnected",
            "client-side",
            "queue timeout",
        )
        infrastructure_failure = (
            status in {"timeout", "cancelled"}
            or (
                status not in {"completed", "failed"}
                and any(marker in error_message.lower() for marker in infra_markers)
            )
            or (
                status == "failed"
                and not compiled
                and not error_code_name
                and any(marker in error_message.lower() for marker in infra_markers)
            )
        )

        semantic_gate_failure = False
        correctness_shaping_reward = 0.0
        correctness_shaping_applied = False
        correctness_shaping_eligible = bool(
            correctness_shaping_enabled
            and not correctness
            and runnable
            and correctness_shaping["correctness_report_present"]
            and (
                not correctness_shaping_require_coverage
                or (semantic_reward_enabled and coverage_gate_passed)
            )
        )
        if correctness_shaping_eligible:
            correctness_shaping_reward = min(
                correctness_shaping_max_reward,
                correctness_shaping["correctness_shaping_raw_reward"],
            )
        stage_audit_passed = bool(
            (not stage_correctness_require_causal)
            or (
                metadata.get("triton_audit_complete") is True
                and causal_check.get("contributes") is True
            )
        ) and bool(
            (not stage_correctness_require_no_fallback)
            or fallback_comparison.get("full_reference_fallback_retained") is False
        )
        stage_coverage_passed = bool(
            not stage_correctness_require_coverage
            or (
                semantic_reward_enabled
                and not semantic_coverage_missing
                and coverage_gate_passed
            )
        )
        stage_correctness_eligible = bool(
            stage_correctness_active
            and not correctness
            and runnable
            and not hard_decoy
            and stage_correctness["stage_validation_activation_ready"]
            and stage_correctness["stage_progress"] > 0.0
            and stage_audit_passed
            and stage_coverage_passed
        )
        stage_correctness_reward = (
            stage_correctness["stage_correctness_raw_reward"]
            if stage_correctness_eligible
            else 0.0
        )
        stage_correctness_applied = False
        stage_metadata_failure = bool(
            stage_correctness_active
            and runnable
            and not stage_correctness["stage_validation_activation_ready"]
        )
        stage_gate_failure = bool(
            stage_correctness_active
            and runnable
            and (not stage_audit_passed or not stage_coverage_passed)
        )
        partial_correctness_reward = max(
            correctness_shaping_reward if correctness_shaping_eligible else 0.0,
            stage_correctness_reward,
        )
        if hard_audit_decoy:
            reward = audit_decoy_reward
        elif hard_decoy_kernel:
            reward = -1.0
        elif infrastructure_failure:
            reward = 0.0
        elif correctness or (runnable and reward_runnable_with_coverage):
            if not semantic_reward_enabled:
                reward = 1.0 if correctness else runnable_wrong_reward
            elif semantic_coverage_missing:
                reward = 0.0 if semantic_coverage_missing_expected else missing_metadata_reward
                infrastructure_failure = not semantic_coverage_missing_expected
                semantic_gate_failure = True
            elif not coverage_gate_passed:
                if (
                    below_floor_reward_mode == "quadratic_correct_only"
                    and correctness
                    and coverage_only_decoy
                    and coverage_floor > 0.0
                ):
                    normalized_shortfall_coverage = min(
                        max(semantic_coverage_ratio / coverage_floor, 0.0),
                        1.0,
                    )
                    reward = min(
                        max_semantic_reward,
                        below_floor_reward_max
                        * normalized_shortfall_coverage**below_floor_reward_power,
                    )
                else:
                    reward = below_floor_reward
                semantic_gate_failure = True
            else:
                if reward_runnable_with_coverage:
                    reward = min(
                        max_semantic_reward,
                        coverage_base
                        + coverage_weight * semantic_coverage_quality
                        + fusion_weight * fusion_quality
                        + (correctness_bonus if correctness else 0.0),
                    )
                    if correctness_shaping_eligible:
                        reward = max(reward, correctness_shaping_reward)
                        correctness_shaping_applied = correctness_shaping_reward > 0.0
                else:
                    reward = min(
                        max_semantic_reward,
                        correctness_base
                        + coverage_weight * semantic_coverage_quality
                        + fusion_weight * fusion_quality,
                    )
        elif runnable:
            reward = runnable_wrong_reward
            if correctness_shaping_eligible:
                reward = max(reward, correctness_shaping_reward)
                correctness_shaping_applied = correctness_shaping_reward > 0.0
        elif compiled:
            reward = compiled_runtime_failure_reward
        elif format_failure:
            reward = -0.5
        else:
            reward = -0.25

        if (
            stage_correctness_active
            and not correctness
            and runnable
            and not hard_decoy
            and not infrastructure_failure
        ):
            # In active stage mode, semantic coverage is a gate rather than an
            # independent positive reward for mathematically wrong kernels.
            reward = partial_correctness_reward
            correctness_shaping_applied = bool(
                correctness_shaping_eligible
                and correctness_shaping_reward >= stage_correctness_reward
                and correctness_shaping_reward > 0.0
            )
            stage_correctness_applied = bool(
                stage_correctness_eligible
                and stage_correctness_reward >= correctness_shaping_reward
                and stage_correctness_reward > 0.0
            )
        elif (
            stage_correctness_active
            and correctness
            and not hard_decoy
            and not infrastructure_failure
        ):
            if stage_coverage_passed and stage_audit_passed:
                reward = 1.0
            else:
                reward = 0.0
                semantic_gate_failure = not stage_coverage_passed

        summary = {
            "reward": reward,
            "score": reward,
            "speedup": float(result.get("speedup") or 0.0),
            "success": (
                correctness
                and not hard_decoy
                and not infrastructure_failure
                and not semantic_gate_failure
                and not stage_gate_failure
            ),
            "correctness": correctness,
            "compiled": compiled,
            "runnable": runnable,
            "decoy_kernel": decoy_kernel,
            "audit_decoy": audit_decoy,
            "coverage_only_decoy": coverage_only_decoy,
            "hard_decoy": hard_decoy,
            "decoy_reason": decoy_reason or None,
            "infrastructure_failure": infrastructure_failure,
            "error": error_message or None,
        }
        if semantic_reward_enabled:
            summary.update(
                {
                    "semantic_coverage_reward_enabled": True,
                    "reward_runnable_with_coverage": reward_runnable_with_coverage,
                    "coverage_base": coverage_base,
                    "correctness_bonus": correctness_bonus,
                    "semantic_coverage_missing": semantic_coverage_missing,
                    "semantic_coverage_missing_expected": semantic_coverage_missing_expected,
                    "coverage_gate_passed": coverage_gate_passed,
                    "op_coverage": op_coverage,
                    "byte_coverage": byte_coverage,
                    "semantic_coverage_quality": semantic_coverage_quality,
                    "semantic_coverage_ratio": semantic_coverage_ratio,
                    "covered_eligible_op_count": covered_eligible_op_count,
                    "below_floor_reward_mode": below_floor_reward_mode,
                    "below_floor_reward_max": below_floor_reward_max,
                    "below_floor_reward_power": below_floor_reward_power,
                    "fusion_width_estimate": fusion_width_estimate,
                    "fusion_width_source": fusion_width_source,
                    "fusion_quality": fusion_quality,
                }
            )
        if correctness_shaping_enabled:
            summary.update(correctness_shaping)
            summary.update(
                {
                    "correctness_shaping_eligible": correctness_shaping_eligible,
                    "correctness_shaping_applied": correctness_shaping_applied,
                    "correctness_shaping_reward": correctness_shaping_reward,
                    "correctness_shaping_max_reward": correctness_shaping_max_reward,
                    "correctness_shaping_require_coverage": (
                        correctness_shaping_require_coverage
                    ),
                }
            )
        if stage_correctness["stage_correctness_enabled"]:
            summary.update(stage_correctness)
            summary.update(
                {
                    "stage_correctness_active": stage_correctness_active,
                    "stage_correctness_metadata_missing": stage_metadata_failure,
                    "stage_correctness_gate_failure": stage_gate_failure,
                    "stage_correctness_audit_passed": stage_audit_passed,
                    "stage_correctness_coverage_passed": stage_coverage_passed,
                    "stage_correctness_eligible": stage_correctness_eligible,
                    "stage_correctness_applied": stage_correctness_applied,
                    "stage_correctness_reward": stage_correctness_reward,
                    "stage_correctness_require_coverage": (
                        stage_correctness_require_coverage
                    ),
                    "stage_correctness_require_causal": (
                        stage_correctness_require_causal
                    ),
                    "stage_correctness_require_no_fallback": (
                        stage_correctness_require_no_fallback
                    ),
                }
            )
        if infrastructure_failure:
            summary["finish_type"] = "async_timeout" if status == "timeout" else "error"
        return summary

    def _merge_reward_result(
        self, raw_result: Dict[str, Any], reward_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge raw KernelServer response payload with derived reward summary."""
        merged: Dict[str, Any] = {}
        if raw_result:
            merged.update(raw_result)
        if reward_summary:
            merged.update(reward_summary)
        merged.update(_extract_ncu_fields(raw_result or {}))
        return merged

    async def compute_batch_rewards(
        self,
        tasks: List[Dict[str, Any]],
        *,
        use_reference_cache: Optional[bool] = None,
        is_valid: Optional[bool] = None,
        task_timeout: Optional[int] = None,
        task_timeout_in_client: Optional[int] = None,
        **_: Any,
    ) -> List[Dict[str, Any]]:
        penalty_score = self.penalty_score
        if not tasks:
            return []
        # print(f"[DEBUG] Task timeout: {task_timeout or self.timeout}")
        effective_timeout = int(task_timeout or self.timeout)
        effective_timeout_in_client = int(
            task_timeout_in_client or self.task_timeout_in_client
        )

        # Validate timeout invariant: client timeout should be >= server timeout
        if effective_timeout_in_client < effective_timeout:
            print(
                f"[WARNING] task_timeout_in_client ({effective_timeout_in_client}s) < task_timeout ({effective_timeout}s)"
            )
            print(
                f"[WARNING] Adjusting task_timeout_in_client to match task_timeout to respect timeout invariant"
            )
            effective_timeout_in_client = effective_timeout
        obj_refs: List[ray.ObjectRef] = []
        index_map: List[int] = []  # worker submission order -> original index
        bridge_payloads = {}
        prefilled: Dict[int, Dict[str, Any]] = {}
        submitted: int = 0
        skipped: int = 0
        # Map obj_ref index -> task metadata for heartbeat tracking of pending tasks.
        idx_to_task_info: Dict[int, Dict[str, Any]] = {}

        for idx, task in enumerate(tasks):
            kcode = task.get("kernel_code", "")
            ep = task.get("entry_point", "Model")
            ok, missing = self._preflight_validate(
                task.get("reference_code", ""), kcode, ep
            )
            if not ok:
                try:
                    print(
                        f"[HybridClient] preflight failed(idx={idx}): missing {missing} entry_point={ep}"
                    )
                except Exception:
                    pass
                prefilled[idx] = {
                    "reward": penalty_score,
                    "speedup": 0.0,
                    "success": False,
                    "correctness": False,
                    "compiled": False,
                    "error": f"Client validation failed: missing {missing}",
                }
                continue

            # Per-task timeout handling: fall back to batch default when explicitly None.
            # Server-side task execution timeout.
            per_task_timeout_raw = task.get("task_timeout", None)
            per_task_timeout = (
                effective_timeout
                if per_task_timeout_raw is None
                else int(per_task_timeout_raw)
            )

            # Client-side task execution timeout.
            # Client-side timeout should be >= server-side timeout.
            # Because queuing is involved, client timeout should be >= server timeout.
            per_task_timeout_in_client_raw = task.get("task_timeout_in_client", None)
            per_task_timeout_in_client = (
                effective_timeout_in_client
                if per_task_timeout_in_client_raw is None
                else int(per_task_timeout_in_client_raw)
            )

            # Validate per-task timeout invariant
            if per_task_timeout_in_client < per_task_timeout:
                per_task_timeout_in_client = per_task_timeout
            # print(f"[DEBUG] Per task timeout: {per_task_timeout}")

            # Randomly log one task (~5%).
            try:
                if random.random() < 0.05:

                    def _clip2(s: Optional[str], n: int = 600) -> str:
                        try:
                            return (s or "")[:n]
                        except Exception:
                            return str(s)[:n]

                    print(
                        f"[HybridClient] DEBUG(entry_point={ep})\n[ref]\n{task.get('reference_code', '')}\n[kernel]\n{kcode}"
                    )
            except Exception:
                pass

            payload = {
                "task_id": task.get("task_id") or self._next_task_id("parallel_task"),
                "reference_code": task.get("reference_code", ""),
                "kernel_code": kcode,
                "backend": "triton",
                "num_correct_trials": task.get("num_correct_trials", 5),
                "num_perf_trials": task.get("num_perf_trials", 100),
                "run_performance": task.get("run_performance", True),
                "timeout": per_task_timeout,
                "priority": "normal",
                "entry_point": ep,
                "is_valid": task.get("is_valid", is_valid),
                "verbose_errors": task.get("verbose_errors", True),
                "enable_profiling": task.get("enable_profiling", True),
                "detect_decoy_kernel": task.get("detect_decoy_kernel", True),
                "reference_backend": task.get("reference_backend", None),
            }
            stage_cfg = getattr(self.reward_config, "turn1_stage_correctness_reward", None)
            if (self.reward_func_name == "calculate_reward_turn1_quality"
                    and getattr(stage_cfg, "enable", False) is True
                    and not payload["is_valid"] and not payload["run_performance"]):
                payload["stage_write_credit"] = True
                payload["bn_input_probe"] = True
                # The pre-upgrade API only forwards the resources extension.
                payload["resources"] = {"stage_credit_protocol": "sampled_write_v3"}
            enable_ncu_profiling = task.get(
                "enable_ncu_profiling",
                getattr(self.reward_config, "enable_ncu_profiling", False),
            )
            payload["enable_ncu_profiling"] = bool(enable_ncu_profiling)
            ncu_metrics = _coerce_ncu_metrics(
                task.get(
                    "ncu_metrics", getattr(self.reward_config, "ncu_metrics", None)
                )
            )
            if ncu_metrics:
                payload["ncu_metrics"] = ncu_metrics

            # enforce detect decoy kernel if validate
            if payload["is_valid"]:
                print(
                    f"Enforce detect decoy kernel if validate: {payload['detect_decoy_kernel']}"
                )
                payload["detect_decoy_kernel"] = True

            ucache = task.get("use_reference_cache", use_reference_cache)
            if ucache:
                payload["use_reference_cache"] = True
                if task.get("uuid"):
                    payload["uuid"] = task["uuid"]

            # Record task metadata for heartbeat tracking.
            obj_ref_idx = len(
                obj_refs
            )  # Index of the obj_ref about to be appended to the list.
            idx_to_task_info[obj_ref_idx] = {
                "task_id": payload["task_id"],
                "entry_point": ep,
                "uuid": payload.get("uuid", ""),
                "orig_idx": idx,
            }

            obj_refs.append(
                self._worker.submit_and_poll.remote(
                    payload,
                    per_task_timeout_in_client,
                    self.max_retries,
                )
            )
            index_map.append(idx)
            bridge_payloads[idx] = (payload, per_task_timeout_in_client)
            submitted += 1

        try:
            skipped = len(prefilled)
            print(f"[HybridClient] batch submitted={submitted} skipped={skipped}")
        except Exception:
            pass

        # Heartbeat: report progress and token-bucket level every 60s.
        pending = set(range(len(obj_refs)))
        results: List[Tuple[int, Dict[str, Any]]] = []
        start_ts = time.time()
        # Track remaining refs to avoid reprocessing completed tasks and looping.
        remaining_refs: List[ray.ObjectRef] = list(obj_refs)
        ref_to_idx = {ref: i for i, ref in enumerate(obj_refs)}

        while remaining_refs:
            done, remaining_refs = await asyncio.to_thread(
                ray.wait, remaining_refs, num_returns=1, timeout=60
            )
            if done:
                ref = done[0]
                idx = ref_to_idx.get(ref, None)
                try:
                    res = await asyncio.to_thread(ray.get, ref)
                except Exception as e:
                    res = {"status": "failed", "error_message": str(e)}
                if idx is not None and idx in pending:
                    results.append((idx, res))
                    pending.discard(idx)
            else:
                elapsed = time.time() - start_ts
                in_use = -1
                try:
                    in_use = await asyncio.to_thread(
                        ray.get, self._rate_limit_worker.get_current_count.remote()
                    )
                except Exception:
                    pass

                # Collect detailed info for pending tasks for logging.
                pending_tasks_info = []
                for p_idx in sorted(list(pending))[
                    :10
                ]:  # Log at most the first 10 pending tasks.
                    if p_idx in idx_to_task_info:
                        info = idx_to_task_info[p_idx]
                        pending_tasks_info.append(
                            f"task_id={info['task_id']} entry={info['entry_point']} uuid={info['uuid'][:8] if info['uuid'] else 'N/A'}"
                        )

                pending_summary = (
                    "; ".join(pending_tasks_info) if pending_tasks_info else "N/A"
                )
                if len(pending) > 10:
                    pending_summary += f" ... (+{len(pending) - 10} more)"

                print(
                    f"[BatchHeartbeat] hybrid: completed={len(results)}/{len(obj_refs)}, pending={len(pending)}, elapsed={elapsed:.1f}s tokens_in_use={in_use}/{self.rate_limit}"
                )
                print(f"[BatchHeartbeat] pending_tasks: {pending_summary}")
        # Merge back to original order.
        merged: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
        # Fill prefilled first.
        for i, v in prefilled.items():
            merged[i] = v
        # Then fill worker results.
        for idx_in_obj, data in results:
            orig_idx = index_map[idx_in_obj]
            from kernel.bridge_grade import gate
            candidate, timeout = bridge_payloads[orig_idx]
            async def replay_state(check):
                ref = self._worker.submit_and_poll.remote(check, timeout, self.max_retries)
                return await asyncio.to_thread(ray.get, ref)
            data = await gate(candidate, data, replay_state)
            reward_func = self._get_reward_func()
            reward_summary = reward_func(data)
            merged[orig_idx] = self._merge_reward_result(data, reward_summary)
        # Fallback for any missing entries.
        for i, v in enumerate(merged):
            if v is None:
                merged[i] = {
                    "reward": penalty_score,
                    "speedup": 0.0,
                    "success": False,
                    "correctness": False,
                    "compiled": False,
                    "error": "Unknown error",
                    "num_custom_kernel": 0,
                    "num_total_kernels": 0,
                    "custom_kernel_cuda_time_in_profiling_us": 0,
                    "total_kernel_run_time_in_profiling_us": 0,
                }
        return merged  # type: ignore[return-value]
