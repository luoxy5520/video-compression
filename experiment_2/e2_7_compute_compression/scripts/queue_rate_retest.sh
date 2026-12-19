#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
experiment=experiment_2/e2_7_compute_compression
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
test -x .venv/bin/python
for gpu in 0 1; do
    (
        echo "shard $gpu waiting for GPU $gpu"
        while true; do
            active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
            [[ -z "$active" ]] && break
            sleep 30
        done
        echo "shard $gpu started at $(date -Is)"
        CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python -u "$experiment/scripts/rate_retest.py" --shard "$gpu"
    ) > "$experiment/logs/B2_gpu$gpu.log" 2>&1 &
    workers[$gpu]=$!
done
failed=0
for worker in "${workers[@]}"; do
    wait "$worker" || failed=1
done
test "$failed" -eq 0
.venv/bin/python "$experiment/scripts/summarize_rate_retest.py"
echo "B2 finished at $(date -Is)"
