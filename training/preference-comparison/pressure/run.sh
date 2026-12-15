#!/usr/bin/env bash
# Read the existing pilot and keep everything from this run in the current folder.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/..:$PWD/../.."
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=6
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_PYTHON="${CUDA_PYTHON:?Set CUDA_PYTHON to the CUDA Python executable}"
xp="${XPU_PYTHON:?Set XPU_PYTHON to the Intel Python executable}"
cu="$CUDA_PYTHON"
driver="$(dirname "$xp")/../lib/libze_intel_gpu.so.1"
if [[ -f "$driver" ]]; then export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-$driver}"; fi
export TRITON_DEFAULT_BACKEND=intel
mkdir -p results logs checkpoints cache
exec 8>cache/run.lock
flock -n 8 || { echo "A run is active in this directory."; exit 1; }

"$xp" settings.py >logs/setup.log
"$cu" prefixes.py
"$cu" fingerprints.py
# Both training processes resume from local complete stages only.
if [[ ! -s results/optimized.json || ! -s results/rollouts.json ]]; then
    echo "Training on the B60 and 5070"
    "$xp" -u rollouts_arc.py >logs/arc.log 2>&1 &
    intel=$!
    "$cu" -u optimize.py >logs/cuda.log 2>&1 &
    cuda=$!
    if ! wait -n "$intel" "$cuda"; then
        kill "$intel" "$cuda" 2>/dev/null || true
        tail -n 12 logs/arc.log logs/cuda.log
        exit 1
    fi
    wait "$intel" 2>/dev/null || test -s results/rollouts.json
    wait "$cuda" 2>/dev/null || test -s results/optimized.json
fi
if [[ ! -s results/frozen.json ]]; then
    echo "Calibrating and locking adapters"
    "$cu" -u freeze_panel.py >logs/freeze.log 2>&1 || { tail -n 20 logs/freeze.log; exit 1; }
fi
if [[ ! -s results/heldout.json ]]; then
    "$cu" heldout.py
fi
if [[ ! -s results/generated.json ]]; then
    echo "Sampling frozen policies"
    "$xp" -u probes.py >logs/probes.log 2>&1 || { tail -n 20 logs/probes.log; exit 1; }
fi
if [[ ! -s results/judgments.json ]]; then
    "$cu" judging.py
fi
if [[ ! -s results/numeric-probe.json ]]; then
    "$cu" numeric_probe.py
fi
if [[ ! -s results/prompt-only.json ]]; then
    "$xp" -u prompt_only.py prefill
    "$cu" -u prompt_only.py check
fi
"$cu" reader.py
"$cu" style_test.py
"$xp" verify.py
python3 bundle.py
python3 progress.py
echo "Open $PWD/reader.html"
