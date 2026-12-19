"""12-arm paired diagnosis, frozen models; historical E2.5 artifacts are read-only."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from resume_core import DIAG,E25,Engine,capture,resume
import probe_runtime
from p0_export_trajectory import save
from state_rates import probe

def atomic_torch(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--samples',nargs='+')
    parser.add_argument('--splits',nargs='+',type=int,default=[10,8])
    args=parser.parse_args()
    assert len(set(args.splits))==len(args.splits) and all(k in (8,10) for k in args.splits)
    (DIAG/'results').mkdir(parents=True,exist_ok=True)
    lock=(DIAG/'results/run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    gates=json.loads((E25/'results/gate0_repro.json').read_text())
    records=[g['source'] for g in gates if g['source']['role']=='historical_development']
    if args.samples:
        records=[next(r for r in records if Path(r['path']).parent.name==sid) for sid in args.samples]
    else:assert len(records)==18
    # Quality normally writes provenance to old E2.5; redirect that one output.
    probe_runtime.ROOT=DIAG
    save(DIAG/'results/run_metadata.json',dict(start=time.time(),device_visibility=os.environ.get('CUDA_VISIBLE_DEVICES'),
         splits=args.splits,samples=[Path(r['path']).parent.name for r in records],
         scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (DIAG/'scripts').glob('*.py')},
         torch=torch.__version__,scope='frozen inference, historical development only; no formal timing claims'))
    engine=Engine();quality=probe_runtime.Quality(engine.pipe.vae)
    for record in records:
        sid=Path(record['path']).parent.name
        folder=DIAG/'results/samples'/sid;folder.mkdir(parents=True,exist_ok=True)
        if all((folder/f'k{k}/complete.json').exists() for k in args.splits):continue
        save(DIAG/'results/STATUS.json',dict(state='running',sample=sid,time=time.time()))
        print(sid,'START',flush=True)
        engine.context(record['prompt'])
        trajectory=folder/'trajectory.pt'
        if trajectory.exists():
            saved=torch.load(trajectory,weights_only=True,map_location='cpu');full=saved['final'];caps=saved['captures']
            if not all(k in caps for k in args.splits):
                full,caps=capture(engine,record['seed'],sorted(set(args.splits)|set(caps)))
                atomic_torch(trajectory,dict(final=full,captures=caps))
        else:
            full,caps=capture(engine,record['seed'],args.splits)
            old=torch.load(record['path'],weights_only=True,map_location='cpu').reshape_as(full)
            if not torch.equal(full,old):raise RuntimeError(f'{sid}: historical final mismatch, max={float((full-old).abs().max())}')
            for k,c in caps.items():
                old_clean=torch.load(E25/'results/trajectories'/sid/f'x0_hat_{k:02d}.pt',weights_only=True)
                assert torch.equal(c['xhat'],old_clean), f'{sid} k{k}: clean prediction differs from P0'
                sigma=c['sigma']
                c['sync']=((1-sigma)*c['xhat'].cuda()+sigma*c['noise'].cuda()).cpu()
                c.update(k=k,seed=record['seed'])
            atomic_torch(trajectory,dict(final=full,captures=caps))
        # Revalidate cached captures too, including newly requested split points.
        old=torch.load(record['path'],weights_only=True,map_location='cpu').reshape_as(full)
        assert torch.equal(full,old), f'{sid}: cached trajectory reference changed'
        changed=False
        for k,c in caps.items():
            old_clean=torch.load(E25/'results/trajectories'/sid/f'x0_hat_{k:02d}.pt',weights_only=True)
            assert torch.equal(c['xhat'],old_clean), f'{sid} k{k}: cached clean prediction mismatch'
            if 'sync' not in c:
                sigma=c['sigma'];c['sync']=((1-sigma)*c['xhat'].cuda()+sigma*c['noise'].cuda()).cpu()
                c.update(k=k,seed=record['seed']);changed=True
        if changed:atomic_torch(trajectory,dict(final=full,captures=caps))
        reference=quality.decode(full)
        for k in args.splits:
            target=folder/f'k{k}';target.mkdir(exist_ok=True)
            if (target/'complete.json').exists():continue
            c=caps[k];rows=[]
            for grid in ('tail','2','4'):
                for state in ('true','sync'):
                    for history in ('keep','reset'):
                        name=f'{state}_{history}_{grid}'
                        path=target/f'{name}.json'
                        if path.exists():rows.append(json.loads(path.read_text()));continue
                        z=c['z'] if state=='true' else c['sync']
                        result=resume(engine,c,k,z,history,grid)
                        exact=bool(torch.equal(result,full))
                        if (state,history,grid)==('true','keep','tail') and not exact:
                            raise RuntimeError(f'{sid} k{k}: original-state/history replay gate failed')
                        image=quality.decode(result)
                        metrics=quality.compare(reference,image)
                        row=dict(sample=sid,k=k,state=state,history=history,grid=grid,
                                 receiver_steps=21-k if grid=='tail' else int(grid),
                                 latent_exact=exact,latent_mse=float((result-full).double().square().mean()),
                                 **metrics)
                        if (state,history,grid)==('sync','reset','tail'):
                            oldpath=E25/'results/refine'/sid/f'R1_clean_skip_k{k}_b0_n{21-k}_sync.json'
                            old=json.loads(oldpath.read_text())
                            row['original_r1_lpips']=old['lpips'];row['original_r1_lpips_abs_difference']=abs(row['lpips']-old['lpips'])
                            if abs(row['lpips']-old['lpips'])>1e-5 or abs(row['psnr_y']-old['psnr_y'])>1e-4:
                                raise RuntimeError(f'{sid} k{k}: original R1 replay differs')
                        atomic_torch(target/f'{name}.pt',result)
                        if sid in ('sample_0000','sample_1028'):
                            from PIL import Image,ImageDraw
                            strip=np.concatenate([image[t] for t in (0,8,16)],axis=1)
                            im=Image.fromarray(strip).resize((1248,240))
                            labeled=Image.new('RGB',(1248,264),'white');labeled.paste(im,(0,24))
                            ImageDraw.Draw(labeled).text((5,5),f'{sid} k={k} {name}; LPIPS={row["lpips"]:.6f}',fill='black')
                            labeled.save(target/f'{name}.png')
                        save(path,row);rows.append(row)
                        print(sid,k,name,'COMPLETE',flush=True)
            rates=probe(target/'streams',c,full)
            save(target/'complete.json',dict(sample=sid,k=k,arms=len(rows),original_state_history_gate=next(r['latent_exact'] for r in rows if (r['state'],r['history'],r['grid'])==('true','keep','tail')),
                                           original_r1_lpips=next(r['lpips'] for r in rows if (r['state'],r['history'],r['grid'])==('sync','reset','tail')),
                                           rate_rows=len(rates['marginal']),history_bytes=rates['history_bytes']))
        print(sid,'COMPLETE',flush=True)
    save(DIAG/'results/STATUS.json',dict(state='complete',samples=len(records),splits=args.splits,time=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as error:
        save(DIAG/'results/STATUS.json',dict(state='failed',error=repr(error),time=time.time()))
        raise
