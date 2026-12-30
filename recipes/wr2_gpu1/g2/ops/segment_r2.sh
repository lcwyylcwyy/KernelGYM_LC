#!/usr/bin/env bash
set -euo pipefail
umask 077
H="$(cd "$(dirname "$0")" && pwd)"
D="$(realpath "$H/..")"
test "$#" = 2
cfg="$2"
export WR2_R3_LINEAGE="${WR2_R3_LINEAGE:-A}"
test "$WR2_R3_LINEAGE" = A
R=/mnt/data/lingc1/rl_correct/bn6500_20261222/wr2_after6950
export WR2_RUNNABLE=1
export BN_START="$1" BN_TARGET=10000
DR="$D/drkernel"
PY=/home/lingc1/anaconda3/envs/drkernel-t34fix-vllm027-cu132/bin/python
exec >>"$R/chunk_screen.log" 2>&1
date -Is
test -e "$HOME/.local/state/drkernel-gpu1-watchdog/paused"
test "$(cat /mnt/data/lingc1/rl_correct/runs/q35_rl_correct_cufix_gpu1_watchdog_wr2_261222_082413_4053889/checkpoints/latest_checkpointed_iteration.txt)" = 7489
exec 9<>/mnt/data/lingc1/rl_correct/runs/q35_cufix4000_gpu1offload.lock
flock -w 120 9
test "$(cat "$R/checkpoints/latest_checkpointed_iteration.txt")" = "$BN_START"
test ! -e "$R/stop_after_save.json"
test ! -e "$R/ssd_writer_error.txt"
test ! -e "$R/driver_started.json"
export CUDA_VISIBLE_DEVICES=GPU-c3f56bd5-f39b-9469-eece-14dad2a09604
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda
export PATH="$(dirname "$PY"):/usr/local/cuda/bin:/usr/bin:/bin"
export PYTHONPATH="$DR:$DR/verl:$DR/verl_patch" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$D/tmp" TMP="$D/tmp" TEMP="$D/tmp"
export RAY_TMPDIR="$(mktemp -d /home/lingc1/training_runs/fXXXX)" RAY_memory_monitor_refresh_ms=0 RAY_DISABLE_MEMORY_MONITOR=1
export DRKERNEL_VLLM_SHARED_GPU_SLEEP_SAFE=1 DRKERNEL_VLLM_WAKEUP_HEADROOM_GIB=8
export DRKERNEL_VLLM_WAKEUP_TIMEOUT_SECONDS=1800 DRKERNEL_VLLM_WAKEUP_POLL_SECONDS=0.25 DRKERNEL_VLLM_WAKEUP_STABLE_POLLS=3
unset RAY_ADDRESS HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
echo "RAY_TMPDIR=$RAY_TMPDIR"
cd "$DR"
"$PY" -B "$H/seal_r2.py" check
"$PY" -B "$H/preflight.py" "$BN_START" "$cfg"
source "$D/store_watch.sh"
unset driver
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$PY" -B -u "$D/ssd_store.py" "$$" 9>&- >>"$R/archive.log" 2>&1 &
ar=$!
trap 'kill "$ar" 2>/dev/null || true; wait "$ar" 2>/dev/null || true' EXIT
for i in {1..240}; do
  if [[ -s "$R/bridge_archive_ready" && $(cat "$R/bridge_archive_ready") == "$BN_START" ]]; then break; fi
  writer_alive
  sleep 1
done
test "$(cat "$R/bridge_archive_ready")" = "$BN_START"
test ! -e "$R/stop_after_save.json"
cat "$R/launch_manifest.json" "$cfg" >>"$R/train.log"
"$PY" -B -c 'from kernel.runnable_slot import startup; print(startup())' >>"$R/train.log"
"$PY" -B -u -c 'import sys; from omegaconf import OmegaConf; from kernel.main_kernel import run_ppo; run_ppo(OmegaConf.load(sys.argv[1]))' "$cfg" >>"$R/train.log" 2>&1 &
driver=$!
printf '{"pid":%s,"owner":%s}\n' "$driver" "$$" >"$R/driver_started.json"
join_driver
test "$(cat "$R/bridge_archive_ready")" = "$(cat "$R/checkpoints/bn_verified/LATEST")"
date -Is



