#!/usr/bin/env bash
# Reproduce the pilot, the controlled comparison and the extensive training runs.
set -euo pipefail
cd "$(dirname "$0")"
: "${XPU_PYTHON:?Set XPU_PYTHON to an absolute Python executable path}"
: "${CUDA_PYTHON:?Set CUDA_PYTHON to an absolute Python executable path}"
export XPU_PYTHON CUDA_PYTHON
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_ALLOC_CONF=expandable_segments:True
xp="$XPU_PYTHON"
cu="$CUDA_PYTHON"
xpu() {
    local driver
    driver="$(dirname "$xp")/../lib/libze_intel_gpu.so.1"
    if [[ -f "$driver" ]]; then export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-$driver}"; fi
    TRITON_DEFAULT_BACKEND=intel "$xp" -u "$@"
}
pilot() {
    # Never refit the supervised reference underneath existing comparison policies.
    if [[ -e preference-comparison/results/design.json ]]; then
        echo "A comparison already uses this reference. Use a fresh clone for a new fit." >&2
        exit 1
    fi
    "$cu" -u prepare.py --offline
    xpu packed.py
    "$cu" -u reward.py
    xpu features.py
    xpu supervised.py
    xpu policy.py
    xpu stopping.py
    xpu evaluation.py
    xpu verify.py
    "$cu" -u frozen_baseline.py
    "$cu" -u modern_data.py
    "$cu" -u modern_train.py large cuda
    xpu modern_train.py base xpu
    "$cu" -u modern_eval.py
}
case "${1:-all}" in
    pilot) pilot ;;
    comparison) bash preference-comparison/run.sh ;;
    pressure) bash preference-comparison/pressure/run.sh ;;
    all)
        if [[ ! -s results/modernbert/comparison.json ]]; then pilot; fi
        bash preference-comparison/run.sh
        bash preference-comparison/pressure/run.sh
        ;;
    *) echo "Usage: bash training/run.sh [pilot|comparison|pressure|all]" >&2; exit 2 ;;
esac
