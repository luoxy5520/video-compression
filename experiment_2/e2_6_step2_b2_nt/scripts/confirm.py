"""Confirm frozen P3 / H2 at 15% on the remaining historical videos."""
import json
import pathlib
import os
import sys
import subprocess
import time
from statistics import mean
root=pathlib.Path(__file__).resolve().parents[1]
out=root/'followup'
records=json.loads((root.parent/'dataset_manifest.json').read_text())['records']
ids=sorted(pathlib.Path(r['path']).parent.name for r in records if r['role']=='historical_development')
assert len(ids)==len(set(ids))==18
pending=[s for s in ids if not (out/'stage3'/s/'H2.json').exists()]
running={}
while pending or running:
    for gpu,proc in list(running.items()):
        if proc.poll() is not None:
            if proc.returncode:raise RuntimeError(f'GPU {gpu}: {proc.returncode}')
            del running[gpu]
    for gpu in (0,1):
        if gpu in running or not pending:continue
        active=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if active:continue
        batch=pending[:7];del pending[:7]
        log=(root/'logs'/f'confirm_{batch[0]}.log').open('w')
        running[gpu]=subprocess.Popen([sys.executable,str(root/'scripts/followup.py'),'5',*batch,'--policy','3','--winner','H2','--ratio','.15'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
    time.sleep(20)
summary={}
for method in ('H2','oracle'):
    rows=[]
    for sid in ids:
        p=next(p for phase in ('stage5','stage3') if (p:=out/phase/sid/(method+'.json')).exists())
        rows.append(json.loads(p.read_text()))
    summary[method]={k:mean(r[k] for r in rows) for k in ('lpips','dists','ssim','psnr_y','ms','full_ms')}
(out/'development18.json').write_text(json.dumps(summary,indent=2))
