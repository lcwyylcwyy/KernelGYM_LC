"""Tests for the staged first-turn kernel quality reward."""

import math
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kernel.rewards.reward_client import KernelRewardClient
from kernel.workers.reward_manager.kernel_async import build_kernel_reward_tensors


def reward(result, **reward_config):
    stub = types.SimpleNamespace(reward_config=types.SimpleNamespace(**reward_config))
    method = types.MethodType(KernelRewardClient.calculate_reward_turn1_quality, stub)
    return method(result)


def test_compile_failure_is_negative_and_not_infrastructure():
    result = reward(
        {
            "status": "failed",
            "compiled": False,
            "correctness": False,
            "error_code": "COMPILATION_ERROR",
        }
    )
    assert result["reward"] == -0.25
    assert result["infrastructure_failure"] is False


def test_http_5xx_is_masked_as_infrastructure_failure():
    result = reward(
        {
            "status": "failed",
            "compiled": False,
            "correctness": False,
            "error_message": "500 Internal Server Error for url: http://127.0.0.1/evaluate",
        }
    )
    assert result["reward"] == 0.0
    assert result["infrastructure_failure"] is True
    assert result["success"] is False


def test_missing_modelnew_gets_format_penalty():
    result = reward(
        {
            "status": "failed",
            "compiled": False,
            "correctness": False,
            "error": "Client validation failed: missing class ModelNew",
        }
    )
    assert result["reward"] == -0.5
    assert result["infrastructure_failure"] is False


def test_python_syntax_failure_gets_format_penalty():
    result = reward(
        {
            "status": "failed",
            "compiled": False,
            "correctness": False,
            "error_message": "SyntaxError: invalid syntax",
            "error_code": "COMPILATION_ERROR",
        }
    )
    assert result["reward"] == -0.5
    assert result["infrastructure_failure"] is False


def test_runtime_failure_keeps_compile_credit():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "RUNTIME_ERROR",
        }
    )
    assert result["reward"] == 0.15
    assert result["runnable"] is False


def test_runnable_wrong_kernel_gets_partial_credit():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
        }
    )
    assert result["reward"] == 0.4
    assert result["runnable"] is True


def test_partial_credits_can_be_tightened_for_ablation():
    runnable_wrong = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
        },
        turn1_runnable_wrong_reward=0.2,
        turn1_compiled_runtime_failure_reward=0.0,
    )
    runtime_failure = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "RUNTIME_ERROR",
        },
        turn1_runnable_wrong_reward=0.2,
        turn1_compiled_runtime_failure_reward=0.0,
    )
    assert runnable_wrong["reward"] == 0.2
    assert runtime_failure["reward"] == 0.0


def test_correct_kernel_gets_full_credit_without_speedup():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "speedup": 0.01,
        }
    )
    assert math.isclose(result["reward"], 1.0)
    assert result["runnable"] is True


def semantic_reward_config(**overrides):
    values = {
        "enable": True,
        "correctness_base": 0.6,
        "coverage_weight": 0.3,
        "fusion_weight": 0.1,
        "coverage_floor": 0.5,
        "coverage_target": 0.9,
        "fusion_target_width": 3.0,
        "below_floor_reward": 0.0,
        "below_floor_reward_mode": "constant",
        "below_floor_reward_max": 0.1,
        "below_floor_reward_power": 2.0,
        "missing_metadata_reward": 0.0,
        "max_reward": 1.0,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def semantic_metadata(
    op_coverage,
    byte_coverage,
    eligible_ops,
    retained_ops,
    fusion_width=None,
):
    coverage = {
        "op_coverage": op_coverage,
        "byte_coverage": byte_coverage,
        "eligible_reference_op_count": eligible_ops,
        "retained_eligible_op_count": retained_ops,
    }
    if fusion_width is not None:
        coverage["fusion_width"] = fusion_width
    return {"triton_semantic_coverage": coverage}


def correctness_shaping_config(**overrides):
    values = {
        "enable": True,
        "mode": "contract_value_trial",
        "require_coverage_gate": True,
        "max_partial_reward": 0.70,
        "shape_weight": 0.20,
        "contract_weight": 0.20,
        "value_weight": 0.35,
        "trial_weight": 0.15,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def shape_only_shaping_config(**overrides):
    return correctness_shaping_config(
        mode="shape_only",
        max_partial_reward=0.20,
        shape_weight=0.20,
        contract_weight=0.0,
        value_weight=0.0,
        trial_weight=0.0,
        **overrides,
    )


def stage_correctness_config(**overrides):
    values = {
        "enable": True,
        "mode": "active",
        "max_partial_reward": 0.20,
        "min_trials": 2,
        "max_ambiguity_count": 0,
        "require_reward_eligible": True,
        "require_complete_trials": True,
        "require_online_spec": True,
        "require_coverage_gate": True,
        "require_causal_audit": True,
        "require_no_fallback": True,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def stage_validation_metadata(
    statuses,
    *,
    mode="active",
    reward_eligible=True,
    trials=2,
    ambiguous=False,
):
    stages = [
        {
            "id": f"stage_{index}",
            "ordinal": index,
            "dependencies": [] if index == 0 else [f"stage_{index - 1}"],
        }
        for index in range(len(statuses))
    ]
    trial_payloads = []
    for _ in range(trials):
        trial_payloads.append(
            {
                "supported": True,
                "status": "completed",
                "stage_spec": {
                    "liveness_supported": True,
                    "final_output_mapped": True,
                    "truncated": False,
                    "stages": stages,
                },
                "candidate_trace": {"truncated": False},
                "comparison": {
                    "ambiguous_matches": ([{"candidate": "x"}] if ambiguous else []),
                    "stage_results": [
                        {
                            "stage_id": f"stage_{index}",
                            "status": status,
                        }
                        for index, status in enumerate(statuses)
                    ],
                },
            }
        )
    return {
        "stage_validation": {
            "schema_version": 1,
            "mode": mode,
            "generated_online": True,
            "reward_eligible": reward_eligible,
            "raw_intermediate_values_exported": False,
            "hidden_probe_indices": True,
            "supported": True,
            "trials_requested": trials,
            "trials_completed": trials,
            "fresh_input_values_changed": trials > 1,
            "trials": trial_payloads,
        }
    }


def stage_reward_metadata(statuses, **stage_kwargs):
    metadata = semantic_metadata(1.0, 1.0, len(statuses), 0)
    metadata.update(stage_validation_metadata(statuses, **stage_kwargs))
    metadata.update(
        {
            "triton_audit_complete": True,
            "triton_causal_check": {"contributes": True},
            "triton_fallback_audit": {
                "comparison": {"full_reference_fallback_retained": False}
            },
        }
    )
    return metadata


def correctness_report_metadata(
    *,
    element_pass_ratio=None,
    normalized_mae=None,
    dimension_match_ratio=1.0,
    trial_pass_ratio=0.0,
):
    structure = {
        "leaf_count_match": True,
        "container_type_match_ratio": 1.0,
        "dict_keys_match_ratio": 1.0,
        "tensor_type_match_ratio": 1.0,
        "rank_match_ratio": 1.0,
        "dimension_match_ratio": dimension_match_ratio,
        "dtype_match_ratio": 1.0,
    }
    trials = []
    for _ in range(5):
        trial = {"status": "output_value_failure", "structure": structure}
        if element_pass_ratio is not None:
            trial["value"] = {
                "comparable": True,
                "all_values_match": False,
                "leaf_count": 1,
                "matched_leaf_count": 0,
                "mismatches": [
                    {
                        "tensor_metrics": {
                            "metrics_available": True,
                            "element_pass_ratio": element_pass_ratio,
                            "finite_normalized_mae": normalized_mae,
                            "finite_status_match_ratio": 1.0,
                        }
                    }
                ],
            }
        trials.append(trial)
    if element_pass_ratio is None:
        trials = [
            {
                "status": "output_contract_failure",
                "structure": structure,
            }
        ]
    return {
        "correctness_report": {
            "trials_requested": 5,
            "trial_pass_ratio": trial_pass_ratio,
            "primary_symptom": (
                "output_value_mismatch"
                if element_pass_ratio is not None
                else "output_dimension_mismatch"
            ),
            "trials": trials,
        }
    }


def correctness_recovery_semantic_config():
    return semantic_reward_config(
        reward_runnable_with_coverage=True,
        coverage_base=0.0,
        correctness_bonus=1.0,
        correctness_base=0.0,
        coverage_weight=0.0,
        fusion_weight=0.0,
        coverage_floor=0.95,
        coverage_target=1.0,
    )


def coverage_shortfall_metadata(op_coverage, byte_coverage, *, contributes=True):
    metadata = semantic_metadata(op_coverage, byte_coverage, 4, 2)
    metadata.update(
        {
            "audit_decoy": True,
            "decoy_reason": "insufficient_triton_semantic_coverage",
            "triton_audit_complete": True,
            "triton_causal_check": {"contributes": contributes},
            "triton_fallback_audit": {
                "comparison": {"full_reference_fallback_retained": False}
            },
        }
    )
    return metadata


def test_semantic_reward_preserves_a_positive_floor_at_the_clean_gate():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.5, 0.5, 2, 1),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert result["reward"] == 0.6
    assert result["coverage_gate_passed"] is True
    assert result["semantic_coverage_quality"] == 0.0
    assert result["fusion_quality"] == 0.0
    assert result["success"] is True


def test_semantic_reward_reaches_one_for_high_coverage_and_wide_fusion():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.9, 1.0, 4, 1, fusion_width=3),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert math.isclose(result["reward"], 1.0)
    assert result["semantic_coverage_quality"] == 1.0
    assert result["covered_eligible_op_count"] == 3.0
    assert result["fusion_width_estimate"] == 3.0
    assert result["fusion_width_source"] == "server"
    assert result["fusion_quality"] == 1.0


def test_semantic_reward_does_not_infer_fusion_width_from_covered_ops():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.9, 1.0, 4, 1),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert math.isclose(result["reward"], 0.9)
    assert result["covered_eligible_op_count"] == 3.0
    assert result["fusion_width_estimate"] == 0.0
    assert result["fusion_width_source"] == "unavailable"
    assert result["fusion_quality"] == 0.0


def test_semantic_reward_requires_both_coverage_dimensions():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(1.0, 0.5, 2, 1),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert result["reward"] == 0.6
    assert result["semantic_coverage_quality"] == 0.0


def test_semantic_reward_is_limited_by_the_weaker_coverage_dimension():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.7, 1.0, 4, 1),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            fusion_weight=0.0,
        ),
    )
    assert math.isclose(result["semantic_coverage_quality"], 0.5)
    assert math.isclose(result["reward"], 0.75)


def test_semantic_reward_rejects_correct_kernel_below_the_coverage_floor():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.49, 1.0, 2, 1),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert result["reward"] == 0.0
    assert result["coverage_gate_passed"] is False
    assert result["success"] is False


def test_semantic_reward_quadratically_downweights_meaningful_shortfalls():
    config = semantic_reward_config(
        soften_coverage_only_decoy=True,
        below_floor_reward_mode="quadratic_correct_only",
        below_floor_reward_max=0.1,
        below_floor_reward_power=2.0,
    )
    expected = ((0.05, 0.001), (0.1, 0.004), (0.25, 0.025), (0.4, 0.064))

    for coverage, expected_reward in expected:
        result = reward(
            {
                "status": "completed",
                "compiled": True,
                "correctness": True,
                "decoy_kernel": True,
                "metadata": coverage_shortfall_metadata(coverage, coverage),
            },
            turn1_semantic_coverage_reward=config,
        )
        assert math.isclose(result["reward"], expected_reward)
        assert result["coverage_only_decoy"] is True
        assert result["success"] is False


def test_semantic_reward_keeps_identity_like_zero_replacement_as_hard_decoy():
    metadata = coverage_shortfall_metadata(0.25, 0.25)
    metadata["triton_semantic_coverage"]["retained_eligible_op_count"] = 4
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": True,
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            soften_coverage_only_decoy=True,
            below_floor_reward_mode="quadratic_correct_only",
        ),
    )
    assert result["reward"] == -1.0
    assert result["covered_eligible_op_count"] == 0.0
    assert result["coverage_only_decoy"] is False
    assert result["hard_decoy"] is True


def test_continuous_coverage_reward_softens_only_safe_coverage_shortfalls():
    config = semantic_reward_config(
        soften_coverage_only_decoy=True,
        correctness_base=0.2,
        coverage_weight=0.8,
        fusion_weight=0.0,
        coverage_floor=0.0,
        coverage_target=1.0,
    )

    expected = ((0.25, 0.4), (0.5, 0.6), (0.9, 0.92), (1.0, 1.0))
    for coverage, expected_reward in expected:
        result = reward(
            {
                "status": "completed",
                "compiled": True,
                "correctness": True,
                "decoy_kernel": True,
                "metadata": coverage_shortfall_metadata(coverage, coverage),
            },
            turn1_semantic_coverage_reward=config,
        )
        assert math.isclose(result["reward"], expected_reward)
        assert result["semantic_coverage_quality"] == coverage
        assert result["coverage_only_decoy"] is True
        assert result["hard_decoy"] is False
        assert result["success"] is True


def test_coverage_primary_reward_scores_runnable_wrong_kernels():
    config = semantic_reward_config(
        soften_coverage_only_decoy=True,
        reward_runnable_with_coverage=True,
        coverage_base=0.1,
        correctness_bonus=0.1,
        coverage_weight=0.8,
        fusion_weight=0.0,
        coverage_floor=0.5,
        coverage_target=0.9,
    )

    expected = ((0.5, 0.1), (0.7, 0.5), (0.9, 0.9))
    for coverage, expected_reward in expected:
        result = reward(
            {
                "status": "completed",
                "compiled": True,
                "correctness": False,
                "error_code": "CORRECTNESS_ERROR",
                "metadata": semantic_metadata(coverage, coverage, 4, 1),
            },
            turn1_semantic_coverage_reward=config,
        )
        assert math.isclose(result["reward"], expected_reward)
        assert result["success"] is False
        assert result["reward_runnable_with_coverage"] is True


def test_coverage_primary_reward_uses_correctness_only_as_bonus():
    config = semantic_reward_config(
        reward_runnable_with_coverage=True,
        coverage_base=0.1,
        correctness_bonus=0.1,
        coverage_weight=0.8,
        fusion_weight=0.0,
        coverage_floor=0.5,
        coverage_target=0.9,
    )
    wrong = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "metadata": semantic_metadata(0.7, 0.7, 4, 1),
        },
        turn1_semantic_coverage_reward=config,
    )
    correct = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.7, 0.7, 4, 1),
        },
        turn1_semantic_coverage_reward=config,
    )
    assert math.isclose(wrong["reward"], 0.5)
    assert math.isclose(correct["reward"], 0.6)


def test_coverage_primary_reward_softens_safe_wrong_coverage_shortfall():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "decoy_kernel": True,
            "metadata": coverage_shortfall_metadata(0.4, 0.4),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            soften_coverage_only_decoy=True,
            reward_runnable_with_coverage=True,
            coverage_base=0.1,
            correctness_bonus=0.1,
            coverage_weight=0.8,
            fusion_weight=0.0,
            coverage_floor=0.5,
            coverage_target=0.9,
        ),
    )
    assert result["reward"] == 0.0
    assert result["coverage_only_decoy"] is True
    assert result["hard_decoy"] is False


def test_correctness_shaping_ranks_near_numerical_output_above_far_output():
    def shaped_reward(element_pass_ratio, normalized_mae):
        metadata = semantic_metadata(1.0, 1.0, 4, 0)
        metadata.update(
            correctness_report_metadata(
                element_pass_ratio=element_pass_ratio,
                normalized_mae=normalized_mae,
            )
        )
        return reward(
            {
                "status": "completed",
                "compiled": True,
                "correctness": False,
                "error_code": "CORRECTNESS_ERROR",
                "metadata": metadata,
            },
            turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
            turn1_correctness_shaping_reward=correctness_shaping_config(),
            turn1_runnable_wrong_reward=0.0,
        )

    near = shaped_reward(0.9, 0.1)
    far = shaped_reward(0.1, 40.0)

    assert 0.0 < far["reward"] < near["reward"] <= 0.70
    assert near["correctness_shaping_applied"] is True
    assert near["correctness_primary_symptom"] == "output_value_mismatch"


def test_shape_only_shaping_ignores_dtype_values_and_trial_pass_ratio():
    def shaped_reward(*, dtype_match_ratio, element_pass_ratio, trial_pass_ratio):
        metadata = semantic_metadata(1.0, 1.0, 4, 0)
        metadata.update(
            correctness_report_metadata(
                element_pass_ratio=element_pass_ratio,
                normalized_mae=100.0,
                trial_pass_ratio=trial_pass_ratio,
            )
        )
        for trial in metadata["correctness_report"]["trials"]:
            trial["structure"]["dtype_match_ratio"] = dtype_match_ratio
        return reward(
            {
                "status": "completed",
                "compiled": True,
                "correctness": False,
                "error_code": "CORRECTNESS_ERROR",
                "metadata": metadata,
            },
            turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
            turn1_correctness_shaping_reward=shape_only_shaping_config(),
            turn1_runnable_wrong_reward=0.0,
        )

    weak_values = shaped_reward(
        dtype_match_ratio=0.0,
        element_pass_ratio=0.0,
        trial_pass_ratio=0.0,
    )
    stronger_values = shaped_reward(
        dtype_match_ratio=1.0,
        element_pass_ratio=0.99,
        trial_pass_ratio=0.8,
    )

    assert weak_values["reward"] == 0.20
    assert stronger_values["reward"] == 0.20
    assert weak_values["correctness_shape_score"] == 1.0
    assert weak_values["correctness_value_reward"] == 0.0
    assert weak_values["correctness_trial_reward"] == 0.0


def test_shape_only_shaping_rewards_partial_dimension_match_only():
    metadata = semantic_metadata(1.0, 1.0, 4, 0)
    metadata.update(correctness_report_metadata(dimension_match_ratio=0.75))
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_correctness_shaping_reward=shape_only_shaping_config(),
        turn1_runnable_wrong_reward=0.0,
    )

    assert math.isclose(result["correctness_shape_score"], 0.75)
    assert math.isclose(result["correctness_shape_reward"], 0.15)
    assert math.isclose(result["reward"], 0.15)

    _, extra = build_kernel_reward_tensors(
        result,
        types.SimpleNamespace(speedup_eps=0.01),
        valid_response_length=4,
    )
    assert extra["correctness_shaping_mode"] == "shape_only"
    assert math.isclose(extra["correctness_shape_score"], 0.75)
    assert math.isclose(extra["correctness_shape_reward"], 0.15)


def test_correctness_shaping_gives_bounded_contract_credit():
    metadata = semantic_metadata(1.0, 1.0, 4, 0)
    metadata.update(correctness_report_metadata(dimension_match_ratio=0.75))
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_correctness_shaping_reward=correctness_shaping_config(),
        turn1_runnable_wrong_reward=0.0,
    )

    assert 0.15 < result["reward"] < 0.20
    assert result["correctness_value_score"] == 0.0
    assert result["correctness_primary_symptom"] == "output_dimension_mismatch"


def test_correctness_shaping_does_not_overreward_output_type_mismatch():
    metadata = semantic_metadata(1.0, 1.0, 4, 0)
    metadata["correctness_report"] = {
        "trials_requested": 5,
        "trial_pass_ratio": 0.0,
        "primary_symptom": "output_type_mismatch",
        "trials": [
            {
                "status": "output_contract_failure",
                "structure": {
                    "leaf_count_match": True,
                    "container_type_match_ratio": 1.0,
                    "dict_keys_match_ratio": 1.0,
                    "tensor_type_match_ratio": 0.0,
                    "rank_match_ratio": 1.0,
                    "dimension_match_ratio": 1.0,
                    "dtype_match_ratio": 1.0,
                },
            }
        ],
    }
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_correctness_shaping_reward=correctness_shaping_config(),
        turn1_runnable_wrong_reward=0.0,
    )

    assert math.isclose(result["correctness_contract_score"], 0.2)
    assert math.isclose(result["reward"], 0.04)


def test_correctness_shaping_never_bypasses_coverage_gate():
    metadata = semantic_metadata(0.94, 1.0, 4, 0)
    metadata.update(
        correctness_report_metadata(
            element_pass_ratio=0.99,
            normalized_mae=0.01,
        )
    )
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_correctness_shaping_reward=correctness_shaping_config(),
        turn1_runnable_wrong_reward=0.0,
    )

    assert result["reward"] == 0.0
    assert result["coverage_gate_passed"] is False
    assert result["correctness_shaping_eligible"] is False
    assert result["correctness_shaping_applied"] is False


def test_correctness_shaping_requires_report_and_preserves_full_reward():
    semantic_config = correctness_recovery_semantic_config()
    shaping_config = correctness_shaping_config()
    wrong = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": semantic_metadata(1.0, 1.0, 4, 0),
        },
        turn1_semantic_coverage_reward=semantic_config,
        turn1_correctness_shaping_reward=shaping_config,
        turn1_runnable_wrong_reward=0.0,
    )
    correct = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(1.0, 1.0, 4, 0),
        },
        turn1_semantic_coverage_reward=semantic_config,
        turn1_correctness_shaping_reward=shaping_config,
    )

    assert wrong["reward"] == 0.0
    assert wrong["correctness_report_present"] is False
    assert correct["reward"] == 1.0
    assert correct["correctness_shaping_eligible"] is False


def test_active_stage_reward_uses_dependency_closed_progress():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": stage_reward_metadata(
                ["direct_custom_match", "direct_custom_match", "unobserved"]
            ),
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(),
        turn1_runnable_wrong_reward=0.4,
    )

    assert math.isclose(result["stage_progress"], 2.0 / 3.0)
    assert result["stage_valid_count"] == 2
    assert result["stage_observable_count"] == 3
    assert result["stage_first_failed_stage"] == "stage_2"
    assert math.isclose(result["reward"], 0.20 * 2.0 / 3.0)
    assert result["stage_correctness_applied"] is True
    assert result["stage_correctness_eligible"] is True


def test_stage_reward_does_not_count_matches_after_broken_dependency():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": stage_reward_metadata(
                ["unobserved", "direct_custom_match", "direct_custom_match"]
            ),
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(),
        turn1_runnable_wrong_reward=0.4,
    )

    assert result["stage_progress"] == 0.0
    assert result["stage_correctness_eligible"] is False
    assert result["reward"] == 0.0


def test_shadow_stage_report_is_observable_but_does_not_change_reward():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": stage_reward_metadata(
                ["direct_custom_match", "unobserved"],
                mode="shadow",
                reward_eligible=False,
            ),
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(mode="shadow"),
        turn1_runnable_wrong_reward=0.0,
    )

    assert result["stage_validation_complete"] is True
    assert result["stage_validation_activation_ready"] is False
    assert result["stage_progress"] == 0.5
    assert result["stage_correctness_active"] is False
    assert result["reward"] == 0.0


def test_active_stage_reward_gives_no_partial_credit_when_report_is_missing():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": semantic_metadata(1.0, 1.0, 2, 0),
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(),
        turn1_runnable_wrong_reward=0.4,
    )

    assert result["reward"] == 0.0
    assert result["stage_validation_rejection_reason"] == "missing_report"
    assert result["stage_correctness_metadata_missing"] is True
    assert result["infrastructure_failure"] is False


def test_active_stage_reward_preserves_full_clean_correct_reward():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": stage_reward_metadata(
                ["unobserved", "unobserved", "final_output_match"]
            ),
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(),
    )

    assert result["reward"] == 1.0
    assert result["stage_progress"] == 0.0
    assert result["stage_correctness_applied"] is False


def test_active_stage_reward_does_not_reject_clean_correct_without_stage_support():
    metadata = semantic_metadata(1.0, 1.0, 2, 0)
    metadata.update(
        {
            "triton_audit_complete": True,
            "triton_causal_check": {"contributes": True},
            "triton_fallback_audit": {
                "comparison": {"full_reference_fallback_retained": False}
            },
        }
    )
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(),
    )

    assert result["reward"] == 1.0
    assert result["success"] is True
    assert result["stage_correctness_metadata_missing"] is True


def test_reward_tensors_propagate_correctness_shaping_metrics():
    metadata = semantic_metadata(1.0, 1.0, 4, 0)
    metadata.update(
        correctness_report_metadata(
            element_pass_ratio=0.9,
            normalized_mae=0.1,
        )
    )
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "error_code": "CORRECTNESS_ERROR",
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_correctness_shaping_reward=correctness_shaping_config(),
        turn1_runnable_wrong_reward=0.0,
    )
    _, extra = build_kernel_reward_tensors(
        result,
        types.SimpleNamespace(speedup_eps=0.01),
        valid_response_length=4,
    )

    assert extra["correctness_shaping_applied"] is True
    assert extra["correctness_shaping_reward"] == result["reward"]
    assert extra["correctness_primary_symptom"] == "output_value_mismatch"


def test_reward_tensors_propagate_stage_correctness_metrics():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "metadata": stage_reward_metadata(["direct_custom_match", "unobserved"]),
        },
        turn1_semantic_coverage_reward=correctness_recovery_semantic_config(),
        turn1_stage_correctness_reward=stage_correctness_config(),
        turn1_runnable_wrong_reward=0.0,
    )
    _, extra = build_kernel_reward_tensors(
        result,
        types.SimpleNamespace(speedup_eps=0.01),
        valid_response_length=4,
    )

    assert extra["stage_correctness_applied"] is True
    assert extra["stage_correctness_eligible"] is True
    assert extra["stage_valid_count"] == 1
    assert extra["stage_progress"] == 0.5


def test_coverage_primary_reward_keeps_wrong_full_fallback_negative():
    metadata = coverage_shortfall_metadata(0.0, 0.0)
    metadata["decoy_reason"] = "complete_reference_torch_fallback_retained"
    metadata["triton_fallback_audit"]["comparison"][
        "full_reference_fallback_retained"
    ] = True
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": False,
            "decoy_kernel": True,
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            soften_coverage_only_decoy=True,
            reward_runnable_with_coverage=True,
        ),
    )
    assert result["reward"] == -1.0
    assert result["hard_decoy"] is True


def test_continuous_coverage_reward_does_not_soften_without_explicit_opt_in():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": True,
            "metadata": coverage_shortfall_metadata(0.25, 0.25),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            coverage_floor=0.0,
            coverage_target=1.0,
        ),
    )
    assert result["reward"] == -1.0
    assert result["coverage_only_decoy"] is False
    assert result["hard_decoy"] is True
    assert result["success"] is False


def test_continuous_coverage_reward_keeps_noncausal_kernel_hard_negative():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": True,
            "metadata": coverage_shortfall_metadata(
                0.25,
                0.25,
                contributes=False,
            ),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            soften_coverage_only_decoy=True,
            correctness_base=0.2,
            coverage_weight=0.8,
            coverage_floor=0.0,
            coverage_target=1.0,
        ),
    )
    assert result["reward"] == -1.0
    assert result["coverage_only_decoy"] is False
    assert result["hard_decoy"] is True
    assert result["success"] is False


def test_continuous_coverage_reward_keeps_complete_fallback_hard_negative():
    metadata = coverage_shortfall_metadata(0.0, 0.0)
    metadata["decoy_reason"] = "complete_reference_torch_fallback_retained"
    metadata["triton_fallback_audit"]["comparison"][
        "full_reference_fallback_retained"
    ] = True
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": True,
            "metadata": metadata,
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            soften_coverage_only_decoy=True,
            correctness_base=0.2,
            coverage_weight=0.8,
            coverage_floor=0.0,
            coverage_target=1.0,
        ),
    )
    assert result["reward"] == -1.0
    assert result["coverage_only_decoy"] is False
    assert result["hard_decoy"] is True
    assert result["success"] is False


def test_semantic_reward_masks_missing_audit_metadata_as_infrastructure():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert result["reward"] == 0.0
    assert result["semantic_coverage_missing"] is True
    assert result["infrastructure_failure"] is True
    assert result["success"] is False
    assert result["finish_type"] == "error"


def test_semantic_reward_masks_incomplete_audit_metadata_as_infrastructure():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": {
                "triton_semantic_coverage": {
                    "op_coverage": 0.9,
                }
            },
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    assert result["reward"] == 0.0
    assert result["semantic_coverage_missing"] is True
    assert result["infrastructure_failure"] is True
    assert result["success"] is False


def test_reward_tensors_propagate_semantic_coverage_metrics():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "metadata": semantic_metadata(0.9, 1.0, 4, 1, fusion_width=3),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(),
    )
    _, extra = build_kernel_reward_tensors(
        result,
        types.SimpleNamespace(speedup_eps=0.01),
        valid_response_length=4,
    )
    assert extra["coverage_gate_passed"] is True
    assert extra["op_coverage"] == 0.9
    assert extra["byte_coverage"] == 1.0
    assert extra["semantic_coverage_quality"] == 1.0
    assert extra["fusion_width_estimate"] == 3.0
    assert extra["fusion_quality"] == 1.0


def test_reward_tensors_propagate_continuous_coverage_decoy_state():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": True,
            "metadata": coverage_shortfall_metadata(0.25, 0.25),
        },
        turn1_semantic_coverage_reward=semantic_reward_config(
            soften_coverage_only_decoy=True,
            correctness_base=0.2,
            coverage_weight=0.8,
            coverage_floor=0.0,
            coverage_target=1.0,
        ),
    )
    _, extra = build_kernel_reward_tensors(
        result,
        types.SimpleNamespace(speedup_eps=0.01),
        valid_response_length=4,
    )
    assert extra["coverage_only_decoy"] is True
    assert extra["hard_decoy"] is False
    assert extra["decoy_reason"] == "insufficient_triton_semantic_coverage"


def test_decoy_is_negative():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": True,
        }
    )
    assert result["reward"] == -1.0


def test_audit_decoy_has_independent_configurable_penalty():
    result = reward(
        {
            "status": "completed",
            "compiled": True,
            "correctness": True,
            "decoy_kernel": False,
            "metadata": {"audit_decoy": True},
        },
        turn1_audit_decoy_reward=-0.9,
    )
    assert result["reward"] == -0.9
    assert result["audit_decoy"] is True
    assert result["success"] is False


def test_infrastructure_timeout_is_marked_for_loss_masking():
    result = reward({"status": "timeout", "error_message": "client-side timeout"})
    assert result["reward"] == 0.0
    assert result["infrastructure_failure"] is True
    assert result["finish_type"] == "async_timeout"


def test_reward_tensors_include_runnable_and_infrastructure_state():
    result = reward({"status": "timeout", "error_message": "client-side timeout"})
    _, extra = build_kernel_reward_tensors(
        result,
        types.SimpleNamespace(speedup_eps=0.01),
        valid_response_length=4,
    )
    assert extra["runnable"] is False
    assert extra["runnable_tensor"].item() == 0.0
    assert extra["infrastructure_failure"] is True
    assert extra["finish_type"] == "async_timeout"
