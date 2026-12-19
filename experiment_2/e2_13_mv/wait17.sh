#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p e17
exec 9>e17/lock
flock -n 9 || exit 0
test ! -e e17/done || exit 0
echo $$ > e17/pid
trap 'echo failed > e17/status' ERR
idle() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu,uuid --format=csv,noheader,nounits | tr -d ' ' | while IFS=, read -r idx mem pct uuid; do
        if [[ $mem =~ ^[0-9]+$ && $pct == 0 ]] && ((mem<100)) && apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) && [[ -z $apps ]]; then echo "$uuid"; fi
    done
}
echo waiting > e17/status
while true; do
    date -Is > e17/heartbeat
    candidate=$(idle | head -1)
    if [[ -n $candidate ]]; then
        sleep 15
        if idle | grep -Fxq "$candidate"; then break; fi
    fi
    sleep 60
done
echo "training $candidate" > e17/status
CUDA_VISIBLE_DEVICES="$candidate" ../../.venv/bin/python -u joint.py train
echo verifying > e17/status
nice -n 15 ../../.venv/bin/python -u joint.py eval
test "$(wc -l < e17/results.csv)" -eq 91
touch e17/done
echo complete > e17/status
