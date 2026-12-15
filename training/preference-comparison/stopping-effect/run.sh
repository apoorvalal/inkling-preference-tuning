#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../pressure:$PWD/..:$PWD/../.."
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1 RAYON_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="$PWD/.mpl"
if [[ "$1" == report ]]; then
  exec "${ANALYSIS_PYTHON:-python3}" -B report.py
fi
exec "${CUDA_PYTHON:?Set CUDA_PYTHON}" -B "$@"
