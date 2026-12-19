#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
experiment=experiment_2/e2_11_rans
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
exec 9>"$experiment/logs/run.lock"
flock -n 9
for shard in 0 1; do
    (
        .venv/bin/python -u "$experiment/evaluate.py" cpu "$shard"
        echo "Shard $shard waiting for an idle GPU at $(date -Is)"
        until active=$(nvidia-smi -i "$shard" --query-compute-apps=pid --format=csv,noheader) && [[ -z "$active" ]]; do
            sleep 30
        done
        CUDA_VISIBLE_DEVICES="$shard" .venv/bin/python -u "$experiment/evaluate.py" gpu "$shard"
    ) > "$experiment/logs/shard$shard.log" 2>&1 &
    workers[$shard]=$!
done
failed=0
for worker in "${workers[@]}"; do
    wait "$worker" || failed=1
done
test "$failed" -eq 0
echo "E2.11 finished at $(date -Is)"
