"""Real on-disk streams, all decoded by a fresh process; frozen historical I3."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from p0_export_trajectory import ROOT, PROJECT, save

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--decode-batch'); a=p.parse_args()
    torch.set_num_threads(4)
    lvc=module('uniform', PROJECT/'codec/lvc.py')
    neural=module('frozen_e2', PROJECT/'experiment_2/codec.py')
    checkpoint=PROJECT/'experiment_2/checkpoints/I3_lambda128.pt'
    m=neural.load_model(checkpoint).eval().requires_grad_(False)
    model_id=neural.sha(checkpoint)
    if a.decode_batch:
        jobs=json.loads(Path(a.decode_batch).read_text())
        for j in jobs:
            if j['kind']=='lvc':
                rec=lvc.decode(j['stream'])
            else:
                rec=torch.cat([neural.read_stream(s,m,model_id) for s in j['streams']]).permute(1,0,2,3)[None].numpy()
            np.save(j['output'], rec)
        return
    rows=[]
    for complete in sorted((ROOT/'results/trajectories').glob('*/complete.json')):
        folder=complete.parent; sid=folder.name
        for k in (6,8,10,12,16,20):
            leaf=ROOT/'results/streams'/sid/f'k{k:02d}'; leaf.mkdir(parents=True,exist_ok=True)
            if (leaf/'rows.json').exists():
                rows.extend(json.loads((leaf/'rows.json').read_text())); continue
            x=torch.load(folder/f'x0_hat_{k:02d}.pt',weights_only=True).numpy()
            jobs=[]
            for bits in (4,5,6):
                for temporal in ('none','closed_loop'):
                    name=f'INT{bits}_{temporal}'; stream=leaf/(name+'.lvc1')
                    lvc.encode(x,stream,dict(bits=bits,granularity='channel',percentile=100,temporal=temporal),dict(algorithm='zstd'),dict(frames=17,fps=16))
                    jobs.append(dict(kind='lvc',method=name,stream=str(stream),output=str(leaf/(name+'.npy')),actual_bytes=stream.stat().st_size))
            streams=[]
            with torch.no_grad():
                for t,frame in enumerate(torch.from_numpy(x[0]).permute(1,0,2,3)):
                    stream=leaf/f'I3_t{t}.lvc2'; neural.write_stream(stream,m,frame[None],model_id); streams.append(str(stream))
            jobs.append(dict(kind='neural',method='historical_I3_lambda128',streams=streams,output=str(leaf/'I3.npy'),actual_bytes=sum(Path(s).stat().st_size for s in streams)))
            save(leaf/'decode_jobs.json',jobs)
            subprocess.run([sys.executable,__file__,'--decode-batch',str(leaf/'decode_jobs.json')],check=True)
            batch=[]
            for j in jobs:
                rec=np.load(j['output']); assert rec.shape==x.shape and np.isfinite(rec).all()
                batch.append(dict(sample=sid,k=k,method=j['method'],actual_bytes=j['actual_bytes'],latent_mse=float(np.mean((rec-x)**2)),independent_process_decode=True,checkpoint_sha256=model_id if j['kind']=='neural' else None))
            save(leaf/'rows.json',batch); rows.extend(batch)
            print(sid,k,'COMPLETE',flush=True)
    save(ROOT/'results/p2_rate_probe.json',rows)
    import csv
    with (ROOT/'results/p2_rate_probe.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__': main()
