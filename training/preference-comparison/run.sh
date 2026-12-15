#!/usr/bin/env bash
# Run from this folder or invoke by path. Existing completed stages are reused.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/.."
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=6
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_PYTHON="${CUDA_PYTHON:?Set CUDA_PYTHON to the CUDA Python executable}"
xp="${XPU_PYTHON:?Set XPU_PYTHON to the Intel Python executable}"
driver="$(dirname "$xp")/../lib/libze_intel_gpu.so.1"
if [[ -f "$driver" ]]; then export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-$driver}"; fi
export TRITON_DEFAULT_BACKEND=intel
cu="$CUDA_PYTHON"
mkdir -p results cache

run_stage() {
   local output="$1" log="$2"
   shift 2
   if [[ ! -s results/"$output" ]]; then
       echo "Running $log"
       "$@" > "results/$log.log" 2>&1 || { tail -n 16 "results/$log.log"; return 1; }
   fi
}

run_stage design.json design "$xp" -u design.py
run_stage reward-train.json reward "$cu" -u fit_reward.py &
fit_pid=$!
run_stage features.json cache "$xp" -u cache_states.py
wait "$fit_pid"
run_stage dpo-train.json dpo "$cu" -u direct.py
run_stage ppo-train.json ppo "$xp" -u onpolicy.py
if [[ ! -s results/test.json ]]; then
    echo "Matching KL and scoring held-out pairs"
    "$cu" -u calibrate.py >results/match.log 2>&1 || { tail -n 16 results/match.log; exit 1; }
    grep '^judge ' results/match.log >results/judge.log
fi
run_stage sensitivity.json sensitivity "$cu" -u sensitivity.py &
sensitivity_pid=$!
if [[ ! -s results/scores.json ]]; then
    if ! "$cu" -c 'from design import *; assert list(read(OUT/"draws.json")["policies"])==list(ARMS)' 2>/dev/null; then
        echo "Generating replies"
        "$xp" -u draw.py >results/sample.log 2>&1 || { tail -n 16 results/sample.log; exit 1; }
    fi
    run_stage scores.json judges "$cu" -u score_draws.py
fi
wait "$sensitivity_pid"
"$cu" -u analyze.py
"$xp" -u check.py
"$cu" -u ballot.py
