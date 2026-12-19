#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
experiment=experiment_2/e2_7_compute_compression
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
echo "waiting for an idle GPU at $(date -Is)"
while true; do
    for gpu in 0 1; do
        compute=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
        if [[ -z "$compute" ]]; then
            export CUDA_VISIBLE_DEVICES="$gpu"
            echo "Starting smoke on GPU $gpu at $(date -Is)"
            .venv/bin/python -u "$experiment/scripts/run_probes.py" --split smoke
            .venv/bin/python "$experiment/scripts/summarize_probes.py"
            exit 0
        fi
    done
    sleep 30
done
