"""KernelBench toolkit wrapper."""

from __future__ import annotations

from typing import Any, Dict

import torch

from kernelgym.common import ErrorCode
from kernelgym.config import settings
from kernelgym.schema import (
    EvaluationTask,
    EvaluationResult,
    KernelEvaluationResult,
    KernelEvaluationTask,
    ReferenceTimingResult,
    ReferenceTimingTask,
)
from kernelgym.toolkit.validation import validate_code
from kernelgym.toolkit.kernelbench.exec_types import set_seed
from kernelgym.toolkit.kernelbench import pipeline as kernelbench_pipeline
from kernelgym.toolkit.kernelbench.bn_training_policy import training_probe_requested

from ..base import Toolkit


class KernelBenchToolkit(Toolkit):
    """Toolkit adapter around KernelBench evaluation."""

    name = "kernelbench"

    def __init__(self) -> None:
        pass

    def prepare_task(self, task: Dict[str, Any], backend=None) -> Dict[str, Any] | None:
        """Perform deterministic CPU-only kernel compilation before GPU admission."""
        task_type = task.get("task_type", "evaluation")
        if backend is None or task_type not in {"evaluation", "kernel_evaluation"}:
            return None

        if task_type == "evaluation":
            parsed_task = EvaluationTask.from_dict(task)
        else:
            parsed_task = KernelEvaluationTask.from_dict(task)

        artifact = backend.compile(
            parsed_task.kernel_code,
            device=torch.device(parsed_task.device),
            backend=parsed_task.backend,
            entry_point=f"{parsed_task.entry_point}New",
            build_dir=None,
        )
        return {"kernel_artifact": artifact}

    def _resolve_eval_flags(self, task: Any) -> tuple[bool, bool, bool]:
        run_correctness = task.run_correctness
        if run_correctness is None:
            run_correctness = True

        run_triton_detection = task.run_triton_detection
        if run_triton_detection is None:
            run_triton_detection = task.enable_triton_detection
        if run_triton_detection is None:
            run_triton_detection = task.backend == "triton"

        run_performance = task.run_performance
        if run_performance is None:
            run_performance = task.measure_performance
        if run_performance is None:
            run_performance = True

        return run_correctness, run_triton_detection, run_performance

    def evaluate(self, task: Dict[str, Any], backend=None, **kwargs: Any) -> Dict[str, Any]:
        task_type = task.get("task_type", "evaluation")
        prepared = kwargs.get("prepared") or {}
        kernel_artifact = prepared.get("kernel_artifact")
        if task_type == "evaluation":
            result = self.evaluate_kernel(
                EvaluationTask.from_dict(task),
                backend_adapter=backend,
                precompiled_artifact=kernel_artifact,
            )
        elif task_type == "reference_timing":
            result = self.evaluate_reference_timing(
                ReferenceTimingTask.from_dict(task),
                backend_adapter=backend,
            )
        elif task_type == "kernel_evaluation":
            result = self.evaluate_kernel_only(
                KernelEvaluationTask.from_dict(task),
                verbose_errors=task.get("verbose_errors", True),
                enable_profiling=task.get("enable_profiling", settings.enable_profiling),
                enable_ncu_profiling=task.get(
                    "enable_ncu_profiling",
                    settings.enable_ncu_profiling,
                ),
                enable_nsys_profiling=task.get(
                    "enable_nsys_profiling",
                    getattr(settings, "enable_nsys_profiling", False),
                ),
                backend_adapter=backend,
                precompiled_artifact=kernel_artifact,
            )
        else:
            raise ValueError(f"Unknown task_type: {task_type}")

        return result.to_dict()

    def evaluate_kernel(
        self,
        task: EvaluationTask,
        backend_adapter=None,
        precompiled_artifact: Dict[str, Any] | None = None,
    ) -> EvaluationResult:
        device = torch.device(task.device)

        ref_valid, ref_error = validate_code(task.reference_code, task.entry_point)
        if not ref_valid:
            return EvaluationResult(
                task_id=task.task_id,
                compiled=False,
                correctness=False,
                decoy_kernel=False,
                reference_runtime=0.0,
                kernel_runtime=0.0,
                speedup=0.0,
                metadata={"validation_error": ref_error},
                status="failed",
                error_message=f"Reference code validation failed: {ref_error}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

        kernel_entry_point = f"{task.entry_point}New"
        kernel_valid, kernel_error = validate_code(task.kernel_code, kernel_entry_point)
        if not kernel_valid:
            return EvaluationResult(
                task_id=task.task_id,
                compiled=False,
                correctness=False,
                decoy_kernel=False,
                reference_runtime=0.0,
                kernel_runtime=0.0,
                speedup=0.0,
                metadata={"validation_error": kernel_error},
                status="failed",
                error_message=f"Kernel code validation failed: {kernel_error}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

        try:
            seed_num = task.seed_num if getattr(task, "seed_num", None) is not None else 42
            set_seed(seed_num)

            run_correctness, enable_triton_detection, measure_performance = self._resolve_eval_flags(task)
            num_correct_trials = task.num_correct_trials if run_correctness else 0

            enable_profiling = task.enable_profiling
            if enable_profiling is None:
                enable_profiling = settings.enable_profiling
            enable_ncu_profiling = task.enable_ncu_profiling
            if enable_ncu_profiling is None:
                enable_ncu_profiling = settings.enable_ncu_profiling
            enable_nsys_profiling = getattr(task, "enable_nsys_profiling", None)
            if enable_nsys_profiling is None:
                enable_nsys_profiling = getattr(
                    settings, "enable_nsys_profiling", False
                )

            result = kernelbench_pipeline.eval_kernel_against_ref(
                original_model_src=task.reference_code,
                custom_model_src=task.kernel_code,
                seed_num=seed_num,
                num_correct_trials=num_correct_trials,
                num_perf_trials=task.num_perf_trials,
                measure_performance=measure_performance,
                verbose=False,
                device=device,
                backend=task.backend,
                entry_point=task.entry_point,
                enable_profiling=bool(enable_profiling),
                enable_ncu_profiling=bool(enable_ncu_profiling),
                ncu_metrics=task.ncu_metrics or settings.ncu_metrics,
                enable_nsys_profiling=bool(enable_nsys_profiling),
                enable_triton_detection=enable_triton_detection,
                backend_adapter=backend_adapter,
                fresh_performance_inputs=bool(task.fresh_performance_inputs),
                precompiled_artifact=precompiled_artifact,
                bn_input_probe=task.bn_input_probe and not task.is_valid,
                stage_write_credit=task.stage_write_credit and not task.is_valid,
            )

            if not run_correctness:
                if result.metadata is None:
                    result.metadata = {}
                result.metadata["correctness_skipped"] = True

            reference_runtime = kernelbench_pipeline.eval_reference_only(
                original_model_src=task.reference_code,
                seed_num=seed_num,
                num_perf_trials=task.num_perf_trials,
                verbose=False,
                device=device,
                entry_point=task.entry_point,
                backend_adapter=backend_adapter,
                fresh_performance_inputs=bool(task.fresh_performance_inputs),
            ).runtime

            if result.metadata is None:
                result.metadata = {}
            result.metadata.update(
                {
                    "device": str(device),
                    "gpu_name": torch.cuda.get_device_name(device),
                    "backend": task.backend,
                    "num_correct_trials": num_correct_trials + int(result.metadata.get("bn_probe_status") == "applied"),
                    "num_perf_trials": task.num_perf_trials,
                    "seed_num": seed_num,
                    "fresh_performance_inputs": bool(task.fresh_performance_inputs),
                }
            )

            return EvaluationResult.from_kernel_exec_result(task.task_id, result, reference_runtime)

        except Exception as e:
            from kernelgym.utils.error_classifier import classify_error

            error_code = classify_error(str(e), "runtime")
            return EvaluationResult(
                task_id=task.task_id,
                compiled=False,
                correctness=False,
                decoy_kernel=False,
                reference_runtime=0.0,
                kernel_runtime=0.0,
                speedup=0.0,
                metadata={"error": str(e)},
                status="failed",
                error_message=f"Evaluation failed: {str(e)}",
                error_code=error_code,
            )

    def evaluate_reference_timing(
        self, task: ReferenceTimingTask, backend_adapter=None
    ) -> ReferenceTimingResult:
        device = torch.device(task.device)

        ref_valid, ref_error = validate_code(task.reference_code, task.entry_point)
        if not ref_valid:
            return ReferenceTimingResult(
                task_id=task.task_id,
                base_task_id=task.base_task_id,
                reference_runtime=0.0,
                metadata={"validation_error": ref_error},
                status="failed",
                error_message=f"Reference code validation failed: {ref_error}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

        try:
            seed_num = task.seed_num if getattr(task, "seed_num", None) is not None else 42
            set_seed(seed_num)

            if task.reference_backend:
                print(
                    f"[RefTiming] task={task.task_id} reference_backend={task.reference_backend}"
                )

            ref_exec_result = kernelbench_pipeline.eval_reference_only(
                original_model_src=task.reference_code,
                seed_num=seed_num,
                num_perf_trials=task.num_perf_trials,
                verbose=False,
                device=device,
                entry_point=task.entry_point,
                reference_backend=task.reference_backend,
                return_reference_triton=task.return_reference_triton,
                reference_triton_max_chars=task.reference_triton_max_chars,
                backend_adapter=backend_adapter,
                fresh_performance_inputs=bool(task.fresh_performance_inputs),
            )
            reference_runtime = ref_exec_result.runtime

            metadata = {
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(device),
                "backend": task.backend,
                "num_perf_trials": task.num_perf_trials,
            }
            if ref_exec_result.metadata:
                metadata.update(ref_exec_result.metadata)

            return ReferenceTimingResult(
                task_id=task.task_id,
                base_task_id=task.base_task_id,
                reference_runtime=reference_runtime,
                metadata=metadata,
                status="completed",
            )

        except Exception as e:
            from kernelgym.utils.error_classifier import classify_error

            error_code = classify_error(str(e), "runtime")
            return ReferenceTimingResult(
                task_id=task.task_id,
                base_task_id=task.base_task_id,
                reference_runtime=0.0,
                metadata={"error": str(e)},
                status="failed",
                error_message=f"Reference timing failed: {str(e)}",
                error_code=error_code,
            )

    def evaluate_kernel_only(
        self,
        task: KernelEvaluationTask,
        verbose_errors: bool = True,
        enable_profiling: bool = False,
        enable_ncu_profiling: bool = False,
        enable_nsys_profiling: bool = False,
        backend_adapter=None,
        precompiled_artifact: Dict[str, Any] | None = None,
    ) -> KernelEvaluationResult:
        device = torch.device(task.device)

        ref_valid, ref_error = validate_code(task.reference_code, task.entry_point)
        if not ref_valid:
            return KernelEvaluationResult(
                task_id=task.task_id,
                base_task_id=task.base_task_id,
                compiled=False,
                correctness=False,
                decoy_kernel=False,
                kernel_runtime=0.0,
                metadata={"validation_error": ref_error},
                status="failed",
                error_message=f"Reference code validation failed: {ref_error}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

        kernel_entry_point = f"{task.entry_point}New"
        kernel_valid, kernel_error = validate_code(task.kernel_code, kernel_entry_point)
        if not kernel_valid:
            return KernelEvaluationResult(
                task_id=task.task_id,
                base_task_id=task.base_task_id,
                compiled=False,
                correctness=False,
                decoy_kernel=False,
                kernel_runtime=0.0,
                metadata={"validation_error": kernel_error},
                status="failed",
                error_message=f"Kernel code validation failed: {kernel_error}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

        try:
            seed_num = task.seed_num if getattr(task, "seed_num", None) is not None else 42
            set_seed(seed_num)

            run_correctness, enable_triton_detection, measure_performance = self._resolve_eval_flags(task)
            num_correct_trials = task.num_correct_trials if run_correctness else 0

            probe_requested = task.bn_input_probe or training_probe_requested(task)
            # The parent already excluded validation when creating the child.
            # Old API parents drop new schema fields but preserve resources.
            write_credit = task.stage_write_credit or (
                (task.resources or {}).get("stage_credit_protocol") == "sampled_write_v3"
                and task.run_performance is False and task.run_correctness is True
                and task.base_task_id.startswith("parallel_task_")
            )
            result = kernelbench_pipeline.eval_kernel_against_ref(
                original_model_src=task.reference_code,
                custom_model_src=task.kernel_code,
                seed_num=seed_num,
                num_correct_trials=num_correct_trials,
                num_perf_trials=task.num_perf_trials,
                measure_performance=measure_performance,
                verbose=False,
                device=device,
                backend=task.backend,
                entry_point=task.entry_point,
                enable_profiling=enable_profiling,
                enable_ncu_profiling=bool(enable_ncu_profiling),
                ncu_metrics=task.ncu_metrics or settings.ncu_metrics,
                enable_nsys_profiling=bool(
                    enable_nsys_profiling
                    if enable_nsys_profiling
                    else getattr(task, "enable_nsys_profiling", None)
                ),
                enable_triton_detection=enable_triton_detection,
                backend_adapter=backend_adapter,
                fresh_performance_inputs=bool(task.fresh_performance_inputs),
                precompiled_artifact=precompiled_artifact,
                bn_input_probe=probe_requested,
                stage_write_credit=write_credit,
            )
            if probe_requested:
                meta = result.metadata or {}
                print(f"[BN-PROBE] {task.task_id} status={meta.get('bn_probe_status')} "
                      f"trials={meta.get('correctness_trials')} stage={meta.get('stage_bn_probe_status')}")

            if not run_correctness:
                if result.metadata is None:
                    result.metadata = {}
                result.metadata["correctness_skipped"] = True

            if result.metadata is None:
                result.metadata = {}
            result.metadata.update(
                {
                    "device": str(device),
                    "gpu_name": torch.cuda.get_device_name(device),
                    "backend": task.backend,
                    "num_correct_trials": num_correct_trials + int(result.metadata.get("bn_probe_status") == "applied"),
                    "num_perf_trials": task.num_perf_trials,
                }
            )

            if enable_profiling and "profiling" in result.metadata:
                profiling_metrics = result.metadata["profiling"]
                if profiling_metrics:
                    print(
                        f"[DEBUG] Profiling captured {profiling_metrics.get('kernel_count', 0)} kernels"
                    )

            return KernelEvaluationResult.from_kernel_exec_result(
                task.task_id,
                task.base_task_id,
                result,
                verbose_errors=verbose_errors,
            )

        except Exception as e:
            from kernelgym.utils.error_classifier import classify_error

            error_code = classify_error(str(e), "runtime")
            return KernelEvaluationResult(
                task_id=task.task_id,
                base_task_id=task.base_task_id,
                compiled=False,
                correctness=False,
                decoy_kernel=False,
                kernel_runtime=0.0,
                metadata={"error": str(e)},
                status="failed",
                error_message=f"Kernel evaluation failed: {str(e)}",
                error_code=error_code,
            )
