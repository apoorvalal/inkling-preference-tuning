#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../pressure:$PWD/..:$PWD/../.."
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1 RAYON_NUM_THREADS=4
if [[ "$1" == "xpu" ]]; then
    export TRITON_DEFAULT_BACKEND=intel
    driver="$(dirname "$XPU_PYTHON")/../lib/libze_intel_gpu.so.1"
    if [[ -f "$driver" ]]; then export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-$driver}"; fi
    exec "${XPU_PYTHON:?Set XPU_PYTHON}" -B probe.py
elif [[ "$1" == tail ]]; then
    exec "${CUDA_PYTHON:?Set CUDA_PYTHON}" -B tail.py
else
    exec "${CUDA_PYTHON:?Set CUDA_PYTHON}" -B score.py "$1"
fi
