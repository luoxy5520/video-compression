#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
experiment=experiment_2/e2_7_compute_compression
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
echo "waiting for A1 and the single-token pilot at $(date -Is)"
for dependency in smoke A2; do
    flock "$experiment/logs/$dependency.lock" true
done
count=$(find "$experiment/results/A1" -name DONE.json | wc -l)
test "$count" -ge 6
test -s "$experiment/results/A2/sample_0000/DONE.json"
for phase in A2 B; do
    while true; do
        for gpu in 0 1; do
            compute=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
            if [[ -z "$compute" ]]; then
                export CUDA_VISIBLE_DEVICES="$gpu"
                break 2
            fi
        done
        sleep 30
    done
    echo "Starting $phase on GPU $gpu at $(date -Is)"
    if [[ "$phase" == A2 ]]; then
        .venv/bin/python -u "$experiment/scripts/run_local_probes.py" --split screen6 --output "$experiment/results/A2" > "$experiment/logs/A2_screen6.log" 2>&1
    else
        .venv/bin/python -u "$experiment/scripts/run_streams.py" > "$experiment/logs/B_screen6.log" 2>&1
    fi
    .venv/bin/python "$experiment/scripts/summarize_next.py" "$phase"
    echo "Completed $phase at $(date -Is)"
done
