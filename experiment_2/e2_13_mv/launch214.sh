set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gpu=$2
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
for stage in gpu lat h; do
    CUDA_VISIBLE_DEVICES=$gpu nohup ../../.venv/bin/python -u rd214.py "$1" "$stage" > "$1-$stage.log" 2>&1 </dev/null &
    echo $!
done
