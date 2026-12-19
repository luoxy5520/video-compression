"""Continue dependent comparisons after both Stage 2 shards finish."""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'followup'
SAMPLES=['sample_1004','sample_1024','sample_1030','sample_1033']

def read(phase):
    return [json.loads(p.read_text()) for p in sorted((OUT/f'stage{phase}').glob('*/*.json'))]

def summarize(phase):
    rows=read(phase)
    summary=[]
    for label in sorted({r['label'] for r in rows}):
        group=[r for r in rows if r['label']==label]
        means={k:mean(r[k] for r in group) for k in ('lpips','dists','ssim','psnr_y','ms','latent_mse')}
        summary.append(dict(label=label,n=len(group),skip_fraction=1-mean(sum(r['active']) for r in group)/156000,**means))
    with (OUT/f'stage{phase}_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    return summary

def launch(phase,extra):
    processes=[]
    for gpu,ids in enumerate((SAMPLES[:2],SAMPLES[2:])):
        while subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            time.sleep(10)
        log=(ROOT/'logs'/f'stage{phase}_{gpu}.log').open('w')
        processes.append(subprocess.Popen([sys.executable,str(ROOT/'scripts/followup.py'),str(phase),*ids,*extra],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in processes]
    if any(codes):raise RuntimeError(codes)

while len(read(2))<40:
    for name in ('stage2a.log','stage2b.log'):
        if 'Traceback (most recent call last)' in (ROOT/'logs'/name).read_text():raise RuntimeError(name)
    time.sleep(10)
s2=summarize(2)
policy=min((r for r in s2 if r['label'].startswith('P')),key=lambda r:r['lpips'])['label']
launch(3,['--policy',policy[1:]])
s3=summarize(3)
winner=min((r for r in s3 if r['label'].startswith('H')),key=lambda r:r['lpips'])['label']
launch(4,['--policy',policy[1:],'--winner',winner])
summarize(4)
(OUT/'selection.json').write_text(json.dumps(dict(policy=policy,winner=winner,criterion='minimum mean LPIPS on four fixed development samples')))
