#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
program=experiment_2/e2_9_lossless/horizontal.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
.venv/bin/python -u "$program" cpu
while true; do
    for card in 0 1; do
        if jobs_active=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader) && [[ -z "$jobs_active" ]]; then
            CUDA_VISIBLE_DEVICES="$card" .venv/bin/python -u "$program" gpu
            exit 0
        fi
    done
    sleep 10
done
