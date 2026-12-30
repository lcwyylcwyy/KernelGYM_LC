#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lingc1/NVS/KernelGYM_LC
ENV_DIR=/home/lingc1/anaconda3/envs/qwen35-drkernel-sft-cu132
GPU0=GPU-9875add1-9387-98d2-5dd0-48203300a736
GPU1=GPU-c3f56bd5-f39b-9469-eece-14dad2a09604
role=${1:?Pass correct or speedup as the first argument}
run_id=${2:?Pass a unique run ID as the second argument}
[[ "$run_id" =~ ^[a-z0-9_]+$ && ${#run_id} -le 32 ]]

[[ "$role" == correct && "$run_id" == g1wd_* && "${GPU1_BN_V2:-1}" == 1 ]] || exit 2
pool_end=${A7_POOL_END:-}
unset A7_POOL_END
case "$role" in
  correct)
    [[ $# == 2 ]]
    gpu=$GPU1 gpu_tag=g1 port=18277 replicas=10 slots=10 budget=40
    ;;
  speedup)
    gpu=${3:?Pass the dedicated speedup MIG UUID as the third argument}
    [[ $# == 3 || $# == 4 ]]
    [[ "$gpu" =~ ^MIG-[a-f0-9-]+$ ]]
    port=${4:-18279}
    [[ "$port" =~ ^(18279|18280|18281)$ ]]
    profile=$(timeout 20 nvidia-smi -L | awk -v parent="$GPU0)" -v target="$gpu)" '
      $1 == "GPU" { selected = ($NF == parent) }
      selected && $1 == "MIG" && $NF == target { print $2 }
    ')
    case "$profile" in
      1g.24gb) budget=14 ;;
      2g.48gb) budget=38 ;;
      *) printf 'Unknown GPU0 MIG profile for %s: %s\n' "$gpu" "$profile" >&2; exit 2 ;;
    esac
    gpu_tag=mig replicas=1 slots=1
    ;;
  *) printf 'Unknown profiler role: %s\n' "$role" >&2; exit 2 ;;
esac

if [[ ${RL_SPLIT_PREFLIGHT_ONLY:-0} == 1 ]]; then
  printf 'role=%s port=%s gpu=%s workers=%s admission_slots=%s estimated_gib_budget=%s\n' \
    "$role" "$port" "$gpu" "$replicas" "$slots" "$budget"
  exit
fi

RUN=/home/lingc1/training_runs/rl_profiler_split_20261124/${role}_${run_id}
cd "$ROOT"
set -a
source "$ROOT/.env"
set +a
export PATH="$ENV_DIR/bin:/usr/local/cuda/bin:/usr/bin:/bin"
export PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUDA_HOME=/usr/local/cuda CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export API_HOST=127.0.0.1 API_WORKERS=1 API_RELOAD=false API_PORT="$port"
export REDIS_HOST=127.0.0.1 REDIS_PORT=6379 REDIS_DB=0
unset REDIS_PASSWORD
prefix="rlsplit_${role}_${run_id}"
export REDIS_KEY_PREFIX="$prefix" REDIS_KEY_PREFIX_LEGACY="${prefix}_legacy"
export WORKER_POOL_SIZE=1 MAX_TASKS_PER_WORKER=4
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source "$ROOT/reports/experiments/profiler_ptxas_guard_env.sh"
export KERNELGYM_TRITON_USAGE_DETECTION=1 KERNELGYM_TRITON_AUDIT_FAIL_CLOSED=1
export KERNELGYM_TRITON_CAUSAL_CHECK=1 KERNELGYM_TRITON_FALLBACK_AUDIT=1
export KERNELGYM_TRITON_FULL_FALLBACK_DECOY=1 KERNELGYM_TRITON_SEMANTIC_COVERAGE=1
export KERNELGYM_TRITON_SEMANTIC_COVERAGE_THRESHOLD=0.5
export KERNELGYM_STAGE_VALIDATION=1 KERNELGYM_STAGE_VALIDATION_MODE=active
export KERNELGYM_STAGE_VALIDATION_TRIALS=2 KERNELGYM_STAGE_VALIDATION_SAMPLE_COUNT=64
export KERNELGYM_STAGE_VALIDATION_MAX_STAGES=64 KERNELGYM_STAGE_VALIDATION_MAX_OBSERVATIONS=128
export KERNELGYM_STAGE_VALIDATION_ATOL=0.01 KERNELGYM_STAGE_VALIDATION_RTOL=0.01
export KERNELGYM_STAGE_REFERENCE_CACHE=1
export KERNELGYM_STAGE_REFERENCE_CACHE_DIR=/home/lingc1/training_runs/q35_rl_correct_b4_48graph_from250_gpu1_20261102/stage_reference_cache
export KERNELGYM_STAGE_REFERENCE_CACHE_NAMESPACE=rlcorrect_best1625_20261030
export KERNELGYM_TIERED_FAIL_FAST=1
export KERNELGYM_MEMORY_ADMISSION_ENABLED=1 KERNELGYM_MEMORY_ADMISSION_SLOTS="$slots"
unset KERNELGYM_MEMORY_ADMISSION_SERIAL_ABOVE_GIB
export KERNELGYM_MEMORY_ADMISSION_LARGE_ABOVE_GIB=16 KERNELGYM_MEMORY_ADMISSION_LARGE_CONCURRENCY=2
export KERNELGYM_MEMORY_ADMISSION_INPUT_FACTOR=2 KERNELGYM_MEMORY_ADMISSION_CHECK_GPU_FREE=1
export KERNELGYM_MEMORY_ADMISSION_GPU_HEADROOM_GIB=8
export KERNELGYM_MEMORY_ADMISSION_POLL_SECONDS=0.1 KERNELGYM_MEMORY_ADMISSION_WAIT_LOG_SECONDS=30
export KERNELGYM_MEMORY_ADMISSION_GPU_BUDGET_GIB="$budget"
export KERNELGYM_MEMORY_ADMISSION_LOCK_DIR="$RUN/admission" LOG_DIR="$RUN"
if [[ "$role" == correct && "$run_id" == g1wd_* && "${GPU1_BN_V2:-1}" == 1 ]]; then
  # GPU1 correctness only: frozen sampled_write_v3, F4 and BN v2.
  bn_pin=a7015a0ab24bdc30586b1a8cc37d1127196af928ac440925f75f9fd19874152c
  bn_snapshot="/home/lingc1/training_runs/bn6500_20261222/small_probe/grading_memory2_20261230/snapshots/$bn_pin"
  cd "$bn_snapshot"
  [[ ! -w . && -z "$(find kernelgym \( -type l -o -writable -o \( -type f ! -name '*.py' \) \) -print -quit)" ]]
  actual=$(find kernelgym -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)
  [[ "${actual%% *}" == "$bn_pin" ]]
  policy_sha=$(sha256sum bn-training-v1.template)
  [[ "${policy_sha%% *}" == c40502516c70720e7eacd68d3517f1de6037ba48f2dab03763417de296557525 ]]
  export PYTHONPATH="$bn_snapshot:$ROOT" PYTHONDONTWRITEBYTECODE=1
fi
if [[ "$role" == speedup ]]; then
  export KERNELGYM_MEMORY_ADMISSION_LARGE_CONCURRENCY=1
  export KERNELGYM_MEMORY_ADMISSION_GPU_HEADROOM_GIB=6
  export KERNELGYM_STAGE_REFERENCE_CACHE_DIR="$RUN/stage_reference_cache"
  export KERNELGYM_STAGE_REFERENCE_CACHE_NAMESPACE="$prefix"
fi

mkdir -p "$(dirname "$RUN")"
exec 9>"$(dirname "$RUN")/port_${port}.lock"
flock -n 9
"$ENV_DIR/bin/python" -B "/home/lingc1/training_runs/bn6500_20261222/small_probe/grading_memory2_20261230/deploy/ready7.py" prebind "$run_id" "$pool_end"
mkdir "$RUN"
mkdir "$KERNELGYM_MEMORY_ADMISSION_LOCK_DIR" "$RUN/tmp"
export TMPDIR="$RUN/tmp" TEMP="$RUN/tmp" TMP="$RUN/tmp"
if [[ "$role" == correct && "$run_id" == g1wd_* && "${GPU1_BN_V2:-1}" == 1 ]]; then
  # The policy format is still v1. Its first line binds it to this pool.
  sed "1c\\$prefix" "$bn_snapshot/bn-training-v1.template" > "$RUN/bn-training-v1.allowlist"
  printf '%s\n' "$bn_pin" > "$RUN/profiler_sha256.txt"
  printf '%s\n' "$bn_snapshot" > "$RUN/profiler_root.txt"
fi
exec > >(tee -a "$RUN/controller.log") 2>&1
printf 'role=%s port=%s gpu=%s workers=%s slots=%s budget=%sGiB\n' \
  "$role" "$port" "$gpu" "$replicas" "$slots" "$budget"
pids=()
trap 'trap - EXIT HUP INT TERM; if ((${#pids[@]})); then kill -TERM "${pids[@]}" 2>/dev/null || true; wait "${pids[@]}" 2>/dev/null || true; fi' EXIT HUP INT TERM
"$ENV_DIR/bin/python" -m kernelgym.server.api.server >"$RUN/api.log" 2>&1 &
pids+=("$!")
"$ENV_DIR/bin/python" -B "/home/lingc1/training_runs/bn6500_20261222/small_probe/grading_memory2_20261230/deploy/ready7.py" api "${pids[0]}" "$run_id" "$bn_snapshot" "$pool_end"
for ((replica=0; replica<replicas; replica++)); do
  worker_id="rlc_${role}_${gpu_tag}_${replica}_${run_id}"
  NODE_ID="rtx-${role}-${gpu_tag}-${run_id}" "$ENV_DIR/bin/python" -m kernelgym.worker.single_worker \
    --worker-id "$worker_id" --device cuda:0 --persistent >"$RUN/$worker_id.log" 2>&1 &
  pid=$!
  pids+=("$pid")
  printf '%s\t%s\t%s\n' "$worker_id" "$pid" "$gpu" >>"$RUN/workers.tsv"
  redis-cli HSET "${prefix}:worker_process:${worker_id}" pid "$pid" \
    start_time "$(date -Is)" device cuda:0 physical_gpu "$gpu" >/dev/null
done
wait -n "${pids[@]}"
exit 1
