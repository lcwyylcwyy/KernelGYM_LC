#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
export PYTHONPATH="$PWD/drkernel:$PWD/drkernel/verl:$PWD/drkernel/verl_patch:/home/lingc1/NVS/KernelGYM_LC:/home/lingc1/NVS/KernelGYM_LC/decoy"
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda
export PATH=/home/lingc1/anaconda3/envs/drkernel-t34fix-vllm027-cu132/bin:/usr/local/cuda/bin:/usr/bin:/bin
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VLLM_WORKER_MULTIPROC_METHOD=spawn
export NO_PROXY='127.0.0.1,localhost' no_proxy='127.0.0.1,localhost'
exec /home/lingc1/anaconda3/envs/drkernel-t34fix-vllm027-cu132/bin/python -B -u "$@"
