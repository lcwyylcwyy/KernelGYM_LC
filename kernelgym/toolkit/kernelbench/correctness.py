"""KernelBench correctness helpers (toolkit layer)."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from kernelgym.toolkit.kernelbench.exec_types import (
    KernelExecResult,
    get_error_name,
    set_seed,
)
from kernelgym.toolkit.kernelbench.input_seed import input_seed_context


CORRECTNESS_REPORT_SCHEMA_VERSION = 1
MAX_CORRECTNESS_REPORT_ISSUES = 32
MAX_CORRECTNESS_DIAGNOSTIC_ELEMENTS = 8192


def register_and_format_exception(
    exception_type: str,
    exception_msg: Exception | str,
    metadata: dict,
    verbose: bool = False,
    truncate: bool = False,
    max_length: int = 200,
):
    if verbose:
        print(f"[Exception {exception_type}] {str(exception_msg)} ")

    metadata[exception_type] = exception_msg
    return metadata


def detect_non_materialized_output(t: Any) -> str:
    """Detect reward-hack outputs that fake their shape without materializing the
    data: a zero-stride broadcast/expand view (e.g. `seed.expand(shape)`) or a
    tensor whose physical storage is far smaller than its logical numel. Such an
    output passes allclose but makes the timed forward near-free (it only writes a
    seed), inflating the measured speedup by 10-100x while doing no real work.
    Returns a reason string if hacked, else "". Tensors inside tuples, lists,
    and dictionaries are checked too."""
    if isinstance(t, dict):
        items = t.values()
    elif isinstance(t, (tuple, list)):
        items = t
    else:
        items = None
    if items is not None:
        for item in items:
            why = detect_non_materialized_output(item)
            if why:
                return why
        return ""
    if not isinstance(t, torch.Tensor):
        return ""
    # zero stride on a dimension of size > 1 => broadcast view, not materialized
    for stride, size in zip(t.stride(), t.shape):
        if size > 1 and stride == 0:
            return (
                f"non-materialized output: zero-stride broadcast view "
                f"(shape {tuple(t.shape)}, strides {tuple(t.stride())})"
            )
    # physical storage holds far fewer elements than the logical tensor =>
    # expand/alias trick that avoids the real write
    try:
        storage_bytes = t.untyped_storage().nbytes()
        storage_elems = storage_bytes // max(t.element_size(), 1)
    except Exception:  # noqa: BLE001
        storage_elems = t.numel()
    if t.numel() > 0 and storage_elems * 4 < t.numel():
        return (
            f"non-materialized output: storage holds {storage_elems} elems "
            f"<< numel {t.numel()} (aliased/expanded, not physically written)"
        )
    return ""


def output_structure_error(expected: Any, actual: Any, path: str = "output") -> str:
    """Return the first structural mismatch between nested model outputs."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            return (
                f"Output type mismatch at {path}: expected Tensor, "
                f"got {type(actual).__name__}"
            )
        if expected.shape != actual.shape:
            return (
                f"Output shape mismatch at {path}: expected {expected.shape}, "
                f"got {actual.shape}"
            )
        return ""

    if isinstance(expected, tuple):
        if not isinstance(actual, tuple):
            return (
                f"Output type mismatch at {path}: expected tuple, "
                f"got {type(actual).__name__}"
            )
        if len(expected) != len(actual):
            return (
                f"Output length mismatch at {path}: expected {len(expected)}, "
                f"got {len(actual)}"
            )
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            issue = output_structure_error(
                expected_item, actual_item, f"{path}[{index}]"
            )
            if issue:
                return issue
        return ""

    if isinstance(expected, list):
        if not isinstance(actual, list):
            return (
                f"Output type mismatch at {path}: expected list, "
                f"got {type(actual).__name__}"
            )
        if len(expected) != len(actual):
            return (
                f"Output length mismatch at {path}: expected {len(expected)}, "
                f"got {len(actual)}"
            )
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            issue = output_structure_error(
                expected_item, actual_item, f"{path}[{index}]"
            )
            if issue:
                return issue
        return ""

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return (
                f"Output type mismatch at {path}: expected dict, "
                f"got {type(actual).__name__}"
            )
        if expected.keys() != actual.keys():
            return (
                f"Output key mismatch at {path}: expected {list(expected)}, "
                f"got {list(actual)}"
            )
        for key in expected:
            issue = output_structure_error(
                expected[key], actual[key], f"{path}[{key!r}]"
            )
            if issue:
                return issue
        return ""

    if isinstance(actual, (torch.Tensor, tuple, list, dict)):
        return (
            f"Output type mismatch at {path}: expected {type(expected).__name__}, "
            f"got {type(actual).__name__}"
        )
    return ""


def output_value_mismatch(
    expected: Any,
    actual: Any,
    path: str = "output",
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> tuple[str, float | None, float | None]:
    """Return the first value mismatch and its max/mean tensor difference."""
    if isinstance(expected, torch.Tensor):
        if torch.allclose(expected, actual, atol=atol, rtol=rtol):
            return "", None, None
        if expected.dtype == torch.bool or actual.dtype == torch.bool:
            difference = torch.ne(expected, actual).to(torch.float32)
        else:
            difference = torch.abs(expected - actual).to(torch.float32)
        return (
            f"Output mismatch at {path}",
            torch.max(difference).item(),
            torch.mean(difference).item(),
        )

    if isinstance(expected, (tuple, list)):
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            issue, max_diff, avg_diff = output_value_mismatch(
                expected_item,
                actual_item,
                f"{path}[{index}]",
                atol=atol,
                rtol=rtol,
            )
            if issue:
                return issue, max_diff, avg_diff
        return "", None, None

    if isinstance(expected, dict):
        for key in expected:
            issue, max_diff, avg_diff = output_value_mismatch(
                expected[key],
                actual[key],
                f"{path}[{key!r}]",
                atol=atol,
                rtol=rtol,
            )
            if issue:
                return issue, max_diff, avg_diff
        return "", None, None

    if expected != actual:
        return (
            f"Output mismatch at {path}: expected {expected!r}, got {actual!r}",
            None,
            None,
        )
    return "", None, None


def _output_kind(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return "tensor"
    if isinstance(value, tuple):
        return "tuple"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _count_output_leaves(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_count_output_leaves(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_count_output_leaves(item) for item in value)
    return 1


def _append_report_item(report: dict, key: str, item: dict) -> None:
    items = report.setdefault(key, [])
    if len(items) < MAX_CORRECTNESS_REPORT_ISSUES:
        items.append(item)
    else:
        report[f"{key}_truncated"] = True


def output_structure_report(
    expected: Any,
    actual: Any,
    path: str = "output",
) -> dict:
    """Collect output-contract metrics without changing correctness semantics."""
    report = {
        "schema_version": CORRECTNESS_REPORT_SCHEMA_VERSION,
        "expected_leaf_count": _count_output_leaves(expected),
        "actual_leaf_count": _count_output_leaves(actual),
        "container_count": 0,
        "container_type_match_count": 0,
        "dict_count": 0,
        "dict_keys_match_count": 0,
        "expected_tensor_leaf_count": 0,
        "tensor_pair_count": 0,
        "rank_match_count": 0,
        "exact_shape_match_count": 0,
        "dtype_match_count": 0,
        "dimension_count_compared": 0,
        "dimension_match_count": 0,
        "issues": [],
        "tensor_contracts": [],
    }

    def add_issue(category: str, issue_path: str, **details: Any) -> None:
        _append_report_item(
            report,
            "issues",
            {"category": category, "path": issue_path, **details},
        )

    def visit(expected_item: Any, actual_item: Any, item_path: str) -> None:
        expected_kind = _output_kind(expected_item)
        actual_kind = _output_kind(actual_item)

        if isinstance(expected_item, torch.Tensor):
            report["expected_tensor_leaf_count"] += 1
            contract = {
                "path": item_path,
                "expected_kind": "tensor",
                "actual_kind": actual_kind,
                "tensor_type_match": isinstance(actual_item, torch.Tensor),
                "expected_shape": [int(size) for size in expected_item.shape],
                "expected_dtype": str(expected_item.dtype),
            }
            if not isinstance(actual_item, torch.Tensor):
                add_issue(
                    "output_type_mismatch",
                    item_path,
                    expected_kind="tensor",
                    actual_kind=actual_kind,
                )
                _append_report_item(report, "tensor_contracts", contract)
                return

            report["tensor_pair_count"] += 1
            expected_shape = tuple(expected_item.shape)
            actual_shape = tuple(actual_item.shape)
            rank_match = expected_item.ndim == actual_item.ndim
            max_rank = max(expected_item.ndim, actual_item.ndim)
            dimension_match_mask = [
                (
                    axis < expected_item.ndim
                    and axis < actual_item.ndim
                    and expected_shape[axis] == actual_shape[axis]
                )
                for axis in range(max_rank)
            ]
            exact_shape_match = expected_shape == actual_shape
            dtype_match = expected_item.dtype == actual_item.dtype

            report["rank_match_count"] += int(rank_match)
            report["exact_shape_match_count"] += int(exact_shape_match)
            report["dtype_match_count"] += int(dtype_match)
            report["dimension_count_compared"] += max_rank
            report["dimension_match_count"] += sum(dimension_match_mask)

            contract.update(
                {
                    "actual_shape": [int(size) for size in actual_shape],
                    "actual_dtype": str(actual_item.dtype),
                    "rank_match": rank_match,
                    "dimension_match_mask": dimension_match_mask,
                    "exact_shape_match": exact_shape_match,
                    "dtype_match": dtype_match,
                }
            )
            _append_report_item(report, "tensor_contracts", contract)

            if not rank_match:
                add_issue(
                    "output_rank_mismatch",
                    item_path,
                    expected_rank=expected_item.ndim,
                    actual_rank=actual_item.ndim,
                )
            elif not exact_shape_match:
                add_issue(
                    "output_dimension_mismatch",
                    item_path,
                    expected_shape=contract["expected_shape"],
                    actual_shape=contract["actual_shape"],
                    dimension_match_mask=dimension_match_mask,
                )
            if not dtype_match:
                add_issue(
                    "output_dtype_mismatch",
                    item_path,
                    expected_dtype=contract["expected_dtype"],
                    actual_dtype=contract["actual_dtype"],
                )
            return

        if isinstance(expected_item, (tuple, list)):
            report["container_count"] += 1
            expected_type = type(expected_item)
            if not isinstance(actual_item, expected_type):
                add_issue(
                    "output_type_mismatch",
                    item_path,
                    expected_kind=expected_kind,
                    actual_kind=actual_kind,
                )
                return
            report["container_type_match_count"] += 1
            if len(expected_item) != len(actual_item):
                add_issue(
                    "output_length_mismatch",
                    item_path,
                    expected_length=len(expected_item),
                    actual_length=len(actual_item),
                )
            for index, (expected_child, actual_child) in enumerate(
                zip(expected_item, actual_item)
            ):
                visit(expected_child, actual_child, f"{item_path}[{index}]")
            return

        if isinstance(expected_item, dict):
            report["container_count"] += 1
            report["dict_count"] += 1
            if not isinstance(actual_item, dict):
                add_issue(
                    "output_type_mismatch",
                    item_path,
                    expected_kind="dict",
                    actual_kind=actual_kind,
                )
                return
            report["container_type_match_count"] += 1
            keys_match = expected_item.keys() == actual_item.keys()
            report["dict_keys_match_count"] += int(keys_match)
            if not keys_match:
                add_issue(
                    "output_key_mismatch",
                    item_path,
                    expected_keys=[str(key) for key in expected_item],
                    actual_keys=[str(key) for key in actual_item],
                )
            for key in expected_item:
                if key not in actual_item:
                    continue
                visit(
                    expected_item[key],
                    actual_item[key],
                    f"{item_path}[{key!r}]",
                )
            return

        if isinstance(actual_item, (torch.Tensor, tuple, list, dict)):
            add_issue(
                "output_type_mismatch",
                item_path,
                expected_kind=expected_kind,
                actual_kind=actual_kind,
            )
        elif type(expected_item) is not type(actual_item):
            add_issue(
                "output_scalar_type_mismatch",
                item_path,
                expected_kind=expected_kind,
                actual_kind=actual_kind,
            )

    visit(expected, actual, path)

    tensor_pairs = report["tensor_pair_count"]
    containers = report["container_count"]
    dicts = report["dict_count"]
    compared_dimensions = report["dimension_count_compared"]
    legacy_issue = output_structure_error(expected, actual, path)
    report.update(
        {
            "legacy_structure_match": not legacy_issue,
            "legacy_structure_issue": legacy_issue or None,
            "leaf_count_match": (
                report["expected_leaf_count"] == report["actual_leaf_count"]
            ),
            "container_type_match_ratio": (
                report["container_type_match_count"] / containers
                if containers
                else 1.0
            ),
            "dict_keys_match_ratio": (
                report["dict_keys_match_count"] / dicts if dicts else 1.0
            ),
            "tensor_type_match_ratio": (
                tensor_pairs / report["expected_tensor_leaf_count"]
                if report["expected_tensor_leaf_count"]
                else 1.0
            ),
            "rank_match_ratio": (
                report["rank_match_count"] / tensor_pairs
                if tensor_pairs
                else 1.0
            ),
            "exact_shape_match_ratio": (
                report["exact_shape_match_count"] / tensor_pairs
                if tensor_pairs
                else 1.0
            ),
            "dtype_match_ratio": (
                report["dtype_match_count"] / tensor_pairs
                if tensor_pairs
                else 1.0
            ),
            "dimension_match_ratio": (
                report["dimension_match_count"] / compared_dimensions
                if compared_dimensions
                else 1.0
            ),
        }
    )
    report["strict_tensor_contract_match"] = bool(
        report["legacy_structure_match"] and report["dtype_match_ratio"] == 1.0
    )
    report["strict_output_contract_match"] = not report["issues"]
    report["primary_symptom"] = (
        report["issues"][0]["category"] if report["issues"] else None
    )
    return report


def _sample_tensor_pair(
    expected: torch.Tensor,
    actual: torch.Tensor,
    max_elements: int,
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    if expected.device != actual.device or expected.numel() != actual.numel():
        return None
    numel = expected.numel()
    if numel == 0:
        return expected.detach().reshape(-1), actual.detach().reshape(-1), False
    if numel <= max_elements:
        return expected.detach().reshape(-1), actual.detach().reshape(-1), False
    if not expected.is_contiguous() or not actual.is_contiguous():
        return None

    indices = torch.linspace(
        0,
        numel - 1,
        steps=max_elements,
        device=expected.device,
        dtype=torch.float64,
    ).to(torch.long)
    return (
        expected.detach().view(-1).index_select(0, indices),
        actual.detach().view(-1).index_select(0, indices),
        True,
    )


def _tensor_value_diagnostics(
    expected: torch.Tensor,
    actual: torch.Tensor,
    atol: float,
    rtol: float,
    max_elements: int,
) -> dict:
    sampled_pair = _sample_tensor_pair(expected, actual, max_elements)
    if sampled_pair is None:
        return {
            "metrics_available": False,
            "reason": "incompatible devices/numel or large non-contiguous tensor",
        }

    expected_sample, actual_sample, sampled = sampled_pair
    sample_size = expected_sample.numel()
    diagnostics = {
        "metrics_available": True,
        "sampled": sampled,
        "sample_size": sample_size,
        "total_elements": expected.numel(),
    }
    if sample_size == 0:
        diagnostics.update(
            {
                "element_pass_ratio": 1.0,
                "finite_status_match_ratio": 1.0,
                "finite_pair_ratio": 1.0,
                "zero_status_match_ratio": 1.0,
                "finite_mean_abs_error": 0.0,
                "finite_max_abs_error": 0.0,
                "finite_normalized_mae": 0.0,
                "finite_normalized_error_p90": 0.0,
            }
        )
        return diagnostics

    if expected_sample.dtype == torch.bool or actual_sample.dtype == torch.bool:
        close = expected_sample == actual_sample
        difference = torch.ne(expected_sample, actual_sample).to(torch.float32)
        diagnostics.update(
            {
                "element_pass_ratio": close.to(torch.float32).mean().item(),
                "finite_status_match_ratio": 1.0,
                "finite_pair_ratio": 1.0,
                "zero_status_match_ratio": close.to(torch.float32).mean().item(),
                "finite_mean_abs_error": difference.mean().item(),
                "finite_max_abs_error": difference.max().item(),
                "finite_normalized_mae": None,
                "finite_normalized_error_p90": None,
                "sign_match_ratio": None,
            }
        )
        return diagnostics

    if torch.is_complex(expected_sample) or torch.is_complex(actual_sample):
        expected_numeric = expected_sample.to(torch.complex64)
        actual_numeric = actual_sample.to(torch.complex64)
        sign_match_ratio = None
    else:
        expected_numeric = expected_sample.to(torch.float32)
        actual_numeric = actual_sample.to(torch.float32)
        finite_pair = torch.isfinite(expected_numeric) & torch.isfinite(actual_numeric)
        if finite_pair.any():
            sign_match_ratio = (
                torch.sign(expected_numeric[finite_pair])
                == torch.sign(actual_numeric[finite_pair])
            ).to(torch.float32).mean().item()
        else:
            sign_match_ratio = None

    close = torch.isclose(
        expected_numeric,
        actual_numeric,
        atol=atol,
        rtol=rtol,
        equal_nan=False,
    )
    expected_finite = torch.isfinite(expected_numeric)
    actual_finite = torch.isfinite(actual_numeric)
    finite_pair = expected_finite & actual_finite
    finite_status_match = expected_finite == actual_finite
    zero_status_match = (expected_numeric == 0) == (actual_numeric == 0)

    if finite_pair.any():
        difference = torch.abs(
            expected_numeric[finite_pair] - actual_numeric[finite_pair]
        ).to(torch.float32)
        denominator = atol + rtol * torch.abs(expected_numeric[finite_pair]).to(
            torch.float32
        )
        normalized_error = difference / denominator
        finite_mean_abs_error = difference.mean().item()
        finite_max_abs_error = difference.max().item()
        finite_normalized_mae = normalized_error.mean().item()
        finite_normalized_error_p90 = torch.quantile(normalized_error, 0.9).item()
    else:
        finite_mean_abs_error = None
        finite_max_abs_error = None
        finite_normalized_mae = None
        finite_normalized_error_p90 = None

    diagnostics.update(
        {
            "element_pass_ratio": close.to(torch.float32).mean().item(),
            "finite_status_match_ratio": finite_status_match.to(
                torch.float32
            ).mean().item(),
            "finite_pair_ratio": finite_pair.to(torch.float32).mean().item(),
            "zero_status_match_ratio": zero_status_match.to(
                torch.float32
            ).mean().item(),
            "sign_match_ratio": sign_match_ratio,
            "finite_mean_abs_error": finite_mean_abs_error,
            "finite_max_abs_error": finite_max_abs_error,
            "finite_normalized_mae": finite_normalized_mae,
            "finite_normalized_error_p90": finite_normalized_error_p90,
        }
    )
    return diagnostics


def output_value_report(
    expected: Any,
    actual: Any,
    path: str = "output",
    atol: float = 1e-2,
    rtol: float = 1e-2,
    known_value_issue: str | None = None,
    known_max_difference: float | None = None,
    known_avg_difference: float | None = None,
) -> dict:
    """Collect bounded value diagnostics for structurally compatible outputs."""
    structure_issue = output_structure_error(expected, actual, path)
    leaf_count = _count_output_leaves(expected)
    report = {
        "schema_version": CORRECTNESS_REPORT_SCHEMA_VERSION,
        "comparable": not structure_issue,
        "atol": atol,
        "rtol": rtol,
        "leaf_count": leaf_count,
        "matched_leaf_count": 0,
        "mismatched_leaf_count": 0,
        "mismatches": [],
    }
    if structure_issue:
        report.update(
            {
                "all_values_match": False,
                "leaf_pass_ratio": 0.0,
                "primary_symptom": "output_structure_mismatch",
                "structure_issue": structure_issue,
            }
        )
        return report

    if known_value_issue == "":
        report.update(
            {
                "matched_leaf_count": leaf_count,
                "all_values_match": True,
                "leaf_pass_ratio": 1.0,
                "primary_symptom": None,
            }
        )
        return report

    def add_mismatch(item_path: str, expected_item: Any, actual_item: Any) -> None:
        if len(report["mismatches"]) >= MAX_CORRECTNESS_REPORT_ISSUES:
            report["mismatches_truncated"] = True
            return
        mismatch = {
            "path": item_path,
            "expected_kind": _output_kind(expected_item),
            "actual_kind": _output_kind(actual_item),
        }
        if isinstance(expected_item, torch.Tensor) and isinstance(
            actual_item, torch.Tensor
        ):
            mismatch["tensor_metrics"] = _tensor_value_diagnostics(
                expected_item,
                actual_item,
                atol,
                rtol,
                MAX_CORRECTNESS_DIAGNOSTIC_ELEMENTS,
            )
        _append_report_item(report, "mismatches", mismatch)

    def visit(expected_item: Any, actual_item: Any, item_path: str) -> None:
        if isinstance(expected_item, torch.Tensor):
            try:
                matches = torch.allclose(
                    expected_item,
                    actual_item,
                    atol=atol,
                    rtol=rtol,
                )
            except (RuntimeError, TypeError):
                matches = False
            if matches:
                report["matched_leaf_count"] += 1
            else:
                report["mismatched_leaf_count"] += 1
                add_mismatch(item_path, expected_item, actual_item)
            return

        if isinstance(expected_item, (tuple, list)):
            for index, (expected_child, actual_child) in enumerate(
                zip(expected_item, actual_item)
            ):
                visit(expected_child, actual_child, f"{item_path}[{index}]")
            return

        if isinstance(expected_item, dict):
            for key in expected_item:
                visit(
                    expected_item[key],
                    actual_item[key],
                    f"{item_path}[{key!r}]",
                )
            return

        if expected_item == actual_item:
            report["matched_leaf_count"] += 1
        else:
            report["mismatched_leaf_count"] += 1
            add_mismatch(item_path, expected_item, actual_item)

    if known_value_issue and leaf_count == 1:
        report["mismatched_leaf_count"] = 1
        add_mismatch(path, expected, actual)
    else:
        visit(expected, actual, path)

    report.update(
        {
            "all_values_match": report["mismatched_leaf_count"] == 0,
            "leaf_pass_ratio": (
                report["matched_leaf_count"] / leaf_count if leaf_count else 1.0
            ),
            "primary_symptom": (
                "output_value_mismatch" if report["mismatched_leaf_count"] else None
            ),
        }
    )
    if report["mismatches"]:
        report["mismatches"][0]["legacy_max_difference"] = known_max_difference
        report["mismatches"][0]["legacy_avg_difference"] = known_avg_difference
    return report


def _new_correctness_report(num_correct_trials: int, trial_seeds: list[int]) -> dict:
    return {
        "schema_version": CORRECTNESS_REPORT_SCHEMA_VERSION,
        "atol": 1e-2,
        "rtol": 1e-2,
        "trials_requested": num_correct_trials,
        "trial_seeds": trial_seeds,
        "trials": [],
        "trials_completed": 0,
        "trials_passed": 0,
        "trial_pass_ratio": 0.0,
        "failure_stage": None,
        "primary_symptom": None,
        "strict_correct": False,
    }


def _finalize_correctness_report(
    report: dict,
    pass_count: int,
    failure_stage: str | None,
    primary_symptom: str | None,
    strict_correct: bool,
) -> None:
    report["trials_completed"] = len(report["trials"])
    report["trials_passed"] = pass_count
    report["trial_pass_ratio"] = (
        pass_count / report["trials_requested"]
        if report["trials_requested"]
        else 0.0
    )
    report["failure_stage"] = failure_stage
    report["primary_symptom"] = primary_symptom
    report["strict_correct"] = strict_correct


def _diagnostic_failure_report(stage: str, error: Exception) -> dict:
    return {
        "schema_version": CORRECTNESS_REPORT_SCHEMA_VERSION,
        "metrics_available": False,
        "diagnostic_stage": stage,
        "diagnostic_error_name": get_error_name(error),
        "diagnostic_error": str(error),
    }


def _compact_structure_report(report: dict) -> dict:
    keys = (
        "schema_version",
        "legacy_structure_match",
        "strict_output_contract_match",
        "leaf_count_match",
        "container_type_match_ratio",
        "dict_keys_match_ratio",
        "tensor_type_match_ratio",
        "rank_match_ratio",
        "exact_shape_match_ratio",
        "dtype_match_ratio",
        "dimension_match_ratio",
        "primary_symptom",
    )
    compact = {key: report.get(key) for key in keys}
    compact["detail_level"] = "summary"
    return compact


BN_PROBE_VERSION = "bn-input-channel-affine-v2"


def has_batch_statistics(model: nn.Module) -> bool:
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    return any(
        isinstance(layer, bn_types) and (layer.training or not layer.track_running_stats)
        for layer in model.modules()
    )


def perturb_bn_activation(inputs: list[Any], seed: int) -> str:
    """Only transform a signed, dense primary activation, never masks or auxiliary args."""
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return "unsupported_input"
    x = inputs[0]
    if (
        x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        or x.layout != torch.strided or x.ndim < 2 or not x.numel()
        or not (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last)
                or x.is_contiguous(memory_format=torch.channels_last_3d))
    ):
        return "unsupported_input"
    if any(
        isinstance(t, torch.Tensor) and t.layout == torch.strided
        and t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        for t in inputs[1:]
    ):
        return "aliased_input"
    lo, hi = torch.aminmax(x)
    if not (-16 < lo.item() < 0 < hi.item() < 16):
        return "outside_activation_range"
    # Distinguish channel, sample and global statistics without advancing the
    # model's RNG. Transfer only the 2*C + N coefficients to the input device.
    n, c = x.shape[:2]
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    coeff = torch.empty(2 * c + n, dtype=torch.float32, device="cpu")
    sizes = (c, c, n)
    scale, shift, offset = coeff.split(sizes)
    scale.uniform_(0.5, 2.0, generator=rng)
    shift.uniform_(-1.0, 1.0, generator=rng)
    offset.uniform_(-0.5, 0.5, generator=rng)
    scale, shift, offset = coeff.to(device=x.device, dtype=x.dtype).split(sizes)
    spatial = (1,) * (x.ndim - 2)
    inputs[0] = (
        x.mul(scale.view(1, c, *spatial))
        .add_(shift.view(1, c, *spatial))
        .add_(offset.view(n, 1, *spatial))
    )
    return "applied"


def _valid_probe_reference(output: Any) -> bool:
    if isinstance(output, torch.Tensor) and output.is_floating_point():
        return bool(torch.isfinite(output).all())
    if isinstance(output, dict):
        output = tuple(output.values())
    if isinstance(output, (tuple, list)):
        return all(_valid_probe_reference(item) for item in output)
    return True


def run_and_check_correctness(
    original_model_instance: nn.Module,
    new_model_instance: nn.Module,
    get_inputs_fn: callable,
    metadata: dict,
    num_correct_trials: int,
    verbose: bool = False,
    seed: int = 42,
    device: Any = None,
) -> KernelExecResult:
    pass_count = 0

    metadata["correctness_seed_base"] = int(seed)
    metadata["correctness_fresh_inputs"] = True
    probe = metadata.get("bn_input_probe") == BN_PROBE_VERSION and num_correct_trials > 0

    torch.manual_seed(seed)
    correctness_trial_seeds = [
        int(torch.randint(0, 2**32 - 1, (1,)).item())
        for _ in range(num_correct_trials + int(probe))
    ]
    probe_seed = correctness_trial_seeds.pop() if probe else None
    metadata["correctness_trial_seeds"] = correctness_trial_seeds
    correctness_report = _new_correctness_report(
        num_correct_trials,
        correctness_trial_seeds,
    )
    metadata["correctness_report"] = correctness_report

    with torch.no_grad():
        base_trials = num_correct_trials
        for trial in range(base_trials + int(probe)):
            is_probe = trial == base_trials
            if is_probe and pass_count != base_trials:
                metadata["bn_probe_status"] = "base_failed"
                break
            trial_seed = probe_seed if is_probe else correctness_trial_seeds[trial]
            trial_report = {
                "trial": trial,
                "seed": trial_seed,
                "status": "started",
            }
            if verbose:
                print(f"[Eval] Generating Random Input with seed {trial_seed}")

            with input_seed_context(trial_seed):
                set_seed(trial_seed)
                inputs = get_inputs_fn()
                inputs = [
                    x.cuda(device=device) if isinstance(x, torch.Tensor) else x
                    for x in inputs
                ]

            if is_probe:
                status = perturb_bn_activation(inputs, seed=trial_seed)
                metadata["bn_probe_status"] = status
                if status != "applied":
                    break
                trial_report["input_transform"] = BN_PROBE_VERSION

            set_seed(trial_seed)
            model = original_model_instance.cuda(device=device)

            set_seed(trial_seed)
            model_new = new_model_instance.cuda(device=device)

            print(f"device: {device}")
            print(f"inputs: {inputs[0].device}")

            dual = metadata.get("bn_dual_mode")
            if dual:
                from . import bn_dual
                training = bn_dual.set_trial(model, model_new, dual, trial, trial_report)
                metadata.setdefault("bn_dual_trials", []).append(trial_report["bn_mode"])
            set_seed(trial_seed)
            # A reference in-place op must not change the candidate's probe.
            output = model(inputs[0].clone(), *inputs[1:]) if is_probe else model(*inputs)
            torch.cuda.synchronize(device=device)
            if is_probe:
                # An out-of-domain reference is not evidence of a candidate error.
                if not _valid_probe_reference(output):
                    metadata["bn_probe_status"] = "nonfinite_reference"
                    break
                correctness_trial_seeds.append(trial_seed)
                num_correct_trials += 1
                correctness_report["trials_requested"] = num_correct_trials
            correctness_report["trials"].append(trial_report)

            try:
                set_seed(trial_seed)
                output_new = model_new(*inputs)
                torch.cuda.synchronize(device=device)
                if dual:
                    problem = bn_dual.check_buffers(model, model_new, training)
                    if problem:
                        trial_report.update(status="bn_state_mismatch", primary_symptom=problem)
                        metadata.update(bn_state_error=problem, correctness_issue=problem,
                                        correctness_trials=f"({pass_count} / {num_correct_trials})")
                        _finalize_correctness_report(correctness_report,pass_count,"numerical",problem,False)
                        return KernelExecResult(compiled=True, correctness=False, metadata=metadata)
                structure_issue = output_structure_error(output, output_new)
                try:
                    structure_report = output_structure_report(output, output_new)
                except Exception as diagnostic_error:  # noqa: BLE001
                    structure_report = _diagnostic_failure_report(
                        "output_contract",
                        diagnostic_error,
                    )
                trial_report["structure"] = (
                    structure_report
                    if trial == 0 or structure_issue
                    else _compact_structure_report(structure_report)
                )
                if structure_issue:
                    trial_report["status"] = "output_contract_failure"
                    primary_symptom = structure_report.get(
                        "primary_symptom",
                        "output_structure_mismatch",
                    )
                    trial_report["primary_symptom"] = primary_symptom
                    metadata = register_and_format_exception(
                        "correctness_issue",
                        structure_issue,
                        metadata,
                    )
                    metadata["correctness_issue_name"] = "correctness_issue"
                    if verbose:
                        print(f"[FAIL] trial {trial}: {structure_issue}")
                    _finalize_correctness_report(
                        correctness_report,
                        pass_count,
                        "output_contract",
                        primary_symptom,
                        False,
                    )
                    return KernelExecResult(
                        compiled=True, correctness=False, metadata=metadata
                    )

                hack_reason = detect_non_materialized_output(output_new)
                if hack_reason:
                    trial_report["status"] = "reward_hack"
                    trial_report["primary_symptom"] = "non_materialized_output"
                    metadata["correctness_issue"] = "reward_hack"
                    metadata["reward_hack"] = hack_reason
                    metadata["decoy_kernel"] = True
                    if verbose:
                        print(f"[FAIL] trial {trial}: reward hack — {hack_reason}")
                    _finalize_correctness_report(
                        correctness_report,
                        pass_count,
                        "audit",
                        "non_materialized_output",
                        False,
                    )
                    return KernelExecResult(
                        compiled=True,
                        correctness=False,
                        decoy_kernel=True,
                        metadata=metadata,
                    )

                value_issue, max_diff, avg_diff = output_value_mismatch(
                    output, output_new
                )
                try:
                    value_report = output_value_report(
                        output,
                        output_new,
                        known_value_issue=value_issue,
                        known_max_difference=max_diff,
                        known_avg_difference=avg_diff,
                    )
                except Exception as diagnostic_error:  # noqa: BLE001
                    value_report = _diagnostic_failure_report(
                        "output_value",
                        diagnostic_error,
                    )
                trial_report["value"] = value_report
                if value_issue:
                    trial_report["status"] = "output_value_failure"
                    trial_report["primary_symptom"] = "output_value_mismatch"
                    if max_diff is not None:
                        metadata.setdefault("max_difference", []).append(
                            f"{max_diff:.6f}"
                        )
                    if avg_diff is not None:
                        metadata.setdefault("avg_difference", []).append(
                            f"{avg_diff:.6f}"
                        )
                    metadata["correctness_issue"] = value_issue
                    if verbose:
                        print(f"[FAIL] trial {trial}: {value_issue}")
                    tiered_fail_fast = os.environ.get(
                        "KERNELGYM_TIERED_FAIL_FAST", "0"
                    ).strip().lower() not in {"0", "false", "no", "off"}
                    if tiered_fail_fast:
                        metadata["correctness_fail_fast"] = True
                        metadata["correctness_trials"] = (
                            f"({pass_count} / {num_correct_trials})"
                        )
                        _finalize_correctness_report(
                            correctness_report,
                            pass_count,
                            "numerical",
                            "output_value_mismatch",
                            False,
                        )
                        return KernelExecResult(
                            compiled=True,
                            correctness=False,
                            metadata=metadata,
                        )
                else:
                    trial_report["status"] = "passed"
                    pass_count += 1
                    if verbose:
                        print(f"[PASS] trial {trial}: New Model matches Model")

            except Exception as e:
                trial_report["status"] = "runtime_failure"
                trial_report["primary_symptom"] = get_error_name(e)
                print("[Error] Exception happens during correctness check")
                print(f"Error in launching kernel for ModelNew: {e}")

                metadata = register_and_format_exception(
                    "runtime_error", e, metadata, truncate=False
                )
                metadata["runtime_error_name"] = get_error_name(e)
                _finalize_correctness_report(
                    correctness_report,
                    pass_count,
                    "runtime",
                    get_error_name(e),
                    False,
                )
                return KernelExecResult(
                    compiled=True, correctness=False, metadata=metadata
                )

    if verbose:
        print(
            f"[Eval] Pass count: {pass_count}, num_correct_trials: {num_correct_trials}"
        )

    metadata["correctness_trials"] = f"({pass_count} / {num_correct_trials})"

    if pass_count == num_correct_trials:
        _finalize_correctness_report(
            correctness_report,
            pass_count,
            None,
            None,
            True,
        )
        return KernelExecResult(compiled=True, correctness=True, metadata=metadata)
    _finalize_correctness_report(
        correctness_report,
        pass_count,
        "numerical",
        "output_value_mismatch",
        False,
    )
    return KernelExecResult(compiled=True, correctness=False, metadata=metadata)
