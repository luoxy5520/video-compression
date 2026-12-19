set -eu
for gpu in 0 1;do
    test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
    CUDA_VISIBLE_DEVICES=$gpu nohup ../../.venv/bin/python -u p015.py dev "$gpu" >"p015-$gpu.log" 2>&1 </dev/null &
done
