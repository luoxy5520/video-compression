"""Offline-oracle delta ranking versus random skips and native regridding."""
import json
import random
import torch
from p0_export_trajectory import ROOT, save
from probe_runtime import Engine,Quality

def main():
    torch.set_num_threads(4);engine=Engine();q=Quality(engine.pipe.vae);rows=[]
    for complete in sorted((ROOT/'results/trajectories').glob('*/complete.json')):
        folder=complete.parent;sid=folder.name;record=json.loads(complete.read_text())['source']
        engine.context(record['prompt'])
        full,timing=engine.run(record['seed'])
        expected=torch.load(folder/'final_latent.pt',weights_only=True)
        error=float((full-expected).abs().max())
        if error>1e-4: raise RuntimeError(f'{sid}: standalone engine differs from P0 by {error}; do not compare mixed trajectories')
        ref=q.decode(full)
        stats=json.loads((folder/'stats.json').read_text())
        ranking=sorted(range(2,20),key=lambda k:stats[k-1]['delta'])
        configs=[('S_full',20,[],None)]
        for n in (14,12):
            configs.extend([('S_delta',n,ranking[:20-n],None),('S_regrid',n,[],None)])
            for seed in (17,29,43):configs.append(('S_rand',n,sorted(random.Random(seed).sample(range(2,20),20-n)),seed))
        batch=[]
        for method,n,skips,random_seed in configs:
            out=ROOT/'results/skip'/sid/f'{method}_{n}_{random_seed}.json'
            if out.exists():batch.append(json.loads(out.read_text()));continue
            if method=='S_full':z,t=full,timing
            else:z,t=engine.run(record['seed'],n=n if method=='S_regrid' else 20,skip=skips)
            row=dict(sample=sid,method=method,effective_steps=n,skip_steps=skips,random_seed=random_seed,latent_mse=float((z-full).square().mean()),**t,**q.compare(ref,q.decode(z)),delta_selection='offline full-trajectory oracle; cost excluded, not online adaptive acceleration',timing_scope='one run; GPU synchronized; CFG has 2 DiT forwards/step; not warmed repeated benchmark')
            save(out,row);batch.append(row);print(sid,method,n,random_seed,'COMPLETE',flush=True)
        rows.extend(batch)
    save(ROOT/'results/p3_skip_benchmark.json',rows)

if __name__=='__main__':main()
