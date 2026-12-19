#!/bin/bash
set -eu
cd "$HOME/video-compression-e2/experiment_2/e2_13_mv"
mkdir -p watch215
exec 9>watch215/lock
flock -n 9 || exit 0
echo $$ > watch215/pid
deadline=$(TZ=Asia/Shanghai date -d '2026-12-19 09:00:00' +%s)
declare -A start last
while true; do
 now=$(date +%s)
 if ((now>=deadline)); then echo 'deadline reached'; exit 0; fi
 if snapshot=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits); then
  while IFS=, read -r uuid mem util; do
   mem=${mem// /}; util=${util// /}
   if [[ $uuid == GPU-* && $mem =~ ^[0-9]+$ && $util == 0 ]] && ((mem<100)) &&
      apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) && [[ -z $apps ]]; then
    if ((now-${last[$uuid]:-0}>75)); then start[$uuid]=$now; fi
    last[$uuid]=$now
    elapsed=$((now-${start[$uuid]:-$now}))
    if ((elapsed>2400 && $(date +%s)<deadline)); then
     echo "$(date -Is) starting $uuid after ${elapsed}s idle"
     export CUDA_VISIBLE_DEVICES="$uuid"
     exec ../../.venv/bin/python -u oracle215.py dev
    fi
   else
    unset 'start[$uuid]' 'last[$uuid]'
   fi
  done <<< "$snapshot"
 else
  start=(); last=()
 fi
 echo "$(date -Is) idle seconds: $(for uuid in "${!last[@]}"; do echo "$uuid=$((now-start[$uuid]))"; done | paste -sd ' ')"
 sleep 60
done
