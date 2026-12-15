#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh plan.py > calibration.log 2>&1
bash run.sh sample_path.py > sampling.log 2>&1
