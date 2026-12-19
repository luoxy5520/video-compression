"""Stage 1 only; fixed Step-1 Oracle masks; post-CFG clean recovery.
Diagnostic full forwards run in a separate untimed trajectory and never update sparse caches.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT/'experiment_2/e2_6_token_skip_oracle_probe/scripts'))
import run_oracle_probe as b


def patch(z):
    return z.reshape(16,5,30,2,52,2).permute(1,2,4,3,5,0).reshape(7800,64)


def unpatch(v, runner):
    return runner.model.unpatchify(v[None], runner.grid_sizes)[0].float()


@torch.no_grad()
def trajectory(runner, seed, cc, cu, masks=None, recovery='velocity', diagnostic=False, reference=None):
    s=b.make_scheduler(); gen=torch.Generator(device='cuda').manual_seed(seed)
    z=torch.randn((16,5,60,104),device='cuda',generator=gen)[None]
    kc,ku=[None]*30,[None]*30
    pc=pu=clean=age=None
    history=[]; steps=[]; traces=[]
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast('cuda',dtype=torch.bfloat16):
        for i,t in enumerate(s.timesteps):
            k=i+1; sigma=float(s.sigmas[i]); idx=None if masks is None or k<10 else masks[k]
            forced=0
            if idx is not None and recovery=='clean' and (sigma<1e-6 or clean is None or not torch.isfinite(clean).all()):
                idx=None; forced=7800
            torch.cuda.synchronize(); begin=time.perf_counter()
            vc,pc=runner.forward_step(z[0],t[None],cc,idx,'reuse_kv' if masks is not None else 'full',pc,kc if masks is not None and k>=9 else None)
            vu,pu=runner.forward_step(z[0],t[None],cu,idx,'reuse_kv' if masks is not None else 'full',pu,ku if masks is not None and k>=9 else None)
            v=vu+6*(vc-vu)
            recovery_start=torch.cuda.Event(enable_timing=True); recovery_end=torch.cuda.Event(enable_timing=True)
            recovery_start.record()
            active=torch.ones(7800,device='cuda',dtype=torch.bool) if idx is None else torch.zeros(7800,device='cuda',dtype=torch.bool)
            if idx is not None: active[idx]=True
            xt=patch(z[0]); vt=patch(v)
            if recovery=='clean' and idx is not None and idx.numel()<7800:
                vt[~active]=(xt[~active]-clean[~active])/sigma
                v=unpatch(vt,runner)
            if clean is None:
                clean=xt-sigma*vt; age=torch.full((7800,),k,device='cuda',dtype=torch.long)
            else:
                clean[active]=xt[active]-sigma*vt[active]
            ages=k-age; age[active]=k
            recovery_end.record()
            before=z
            z=s.step(v[None],t,z,return_dict=False,generator=gen)[0]
            torch.cuda.synchronize(); elapsed=(time.perf_counter()-begin)*1000
            assert torch.isfinite(z).all(), f'Nonfinite at {k}'
            row=dict(step=k,sigma=sigma,ms=elapsed,recovery_ms=recovery_start.elapsed_time(recovery_end),forced_tokens=forced,active_tokens=int(active.sum()),cache_age_mean=float(ages[~active].float().mean()) if (~active).any() else 0,cache_age_max=int(ages.max()))
            if diagnostic:
                # Independent full forward at sparse trajectory state: no K/V cache passed.
                fc,_=runner.forward_step(before[0],t[None],cc)
                fu,_=runner.forward_step(before[0],t[None],cu)
                truth=fu+6*(fc-fu)
                row.update(velocity_mse=float((v-truth).square().mean()),clean_mse=float((sigma*(v-truth)).square().mean()),trajectory_mse=float((z.cpu()-reference[i]).square().mean()))
            if masks is None:
                history.append(patch(v).cpu()); traces.append(z.cpu())
            steps.append(row)
    return z.cpu(),steps,history,traces,torch.cuda.max_memory_allocated()


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows)))); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--samples',nargs='+',required=True); p.add_argument('--output',required=True); p.add_argument('--shared-gpu',action='store_true'); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    records=[r for r in json.loads((PROJECT/'experiment_2/dataset_manifest.json').read_text())['records'] if r['role']=='historical_development' and Path(r['path']).parent.name in args.samples]
    assert len(records)==len(args.samples)
    b.save_json(out/'environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0),gpu_id=os.getenv('CUDA_VISIBLE_DEVICES'),shared_gpu=args.shared_gpu,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),samples=args.samples))
    pipe=b.WanT2V(b.WAN_CONFIGS['t2v-1.3B'],'/mnt/data_hdd/models/Wan2.1-T2V-1.3B',t5_cpu=False)
    runner=b.SparseWanRunner(pipe.model); ev=b.QualityEvaluator(pipe.vae)
    pipe.text_encoder.model.cuda(); uraw=pipe.text_encoder([pipe.sample_neg_prompt],pipe.device); pipe.text_encoder.model.cpu(); torch.cuda.empty_cache()
    allrows=[]; allsteps=[]
    for r in records:
        sid=Path(r['path']).parent.name; sd=out/sid; sd.mkdir(exist_ok=True)
        pipe.model.cpu(); torch.cuda.empty_cache(); pipe.text_encoder.model.cuda(); craw=pipe.text_encoder([r['prompt']],pipe.device); pipe.text_encoder.model.cpu(); torch.cuda.empty_cache(); pipe.model.cuda()
        with torch.amp.autocast('cuda',dtype=torch.bfloat16): cc=runner.encode_context(craw); cu=runner.encode_context(uraw)
        b.run_trajectory(runner,r['seed'],cc,cu) # warmup
        full,st,hist,refs,peak=trajectory(runner,r['seed'],cc,cu)
        b.save_json(sd/'full_timing.json',dict(denoising_ms=sum(x['ms'] for x in st),peak_bytes=peak))
        s=b.make_scheduler(); b.save_json(sd/'scheduler.json',dict(timesteps=s.timesteps.cpu().tolist(),sigmas=s.sigmas.cpu().tolist(),sparse_steps=list(range(10,21))))
        # Verify patch ordering against Wan unpatchify.
        assert torch.equal(unpatch(patch(full[0].cuda()),runner).cpu(),full[0])
        ids={k:torch.arange(7800,device='cuda') for k in range(10,21)}
        zero,_,_,_,_=trajectory(runner,r['seed'],cc,cu,ids,'clean')
        original,_,_=b.run_trajectory(runner,r['seed'],cc,cu)
        gate=dict(clean_zero_max_abs=float((zero-full).abs().max()),original_full_max_abs=float((original-full).abs().max()))
        b.save_json(sd/'gate0.json',gate); assert all(v==0 for v in gate.values()),gate
        rgb=ev.decode(full); np.save(sd/'full.npy',rgb)
        torch.save(full,sd/'full_latent.pt')
        for ratio in (.3,.5):
            # Original oracle mutates CUDA copies; CPU history is cloned to prevent aliasing.
            masks=b.compute_oracle_active_indices([v.clone() for v in hist],10,ratio,'oracle_l2')
            torch.save({k:v.cpu() for k,v in masks.items()},sd/f'masks_{ratio}.pt')
            for method in ('velocity','clean'):
                label=f'{method}_{int(ratio*100)}'; print(sid,label,flush=True)
                z,steps,_,_,mem=trajectory(runner,r['seed'],cc,cu,masks,method)
                if method=='velocity':
                    old,_,_=b.run_trajectory(runner,r['seed'],cc,cu,mode='reuse_kv',indices_by_step=masks)
                    delta=float((old-z).abs().max()); assert delta==0,delta
                zd,diag,_,_,_=trajectory(runner,r['seed'],cc,cu,masks,method,True,refs)
                assert torch.equal(z,zd),'diagnostic contaminated trajectory'
                image=ev.decode(z); quality=ev.compare(rgb,image); np.save(sd/f'{label}.npy',image)
                row=dict(sample=sid,method=method,skip_ratio=ratio,**quality,denoising_ms=sum(x['ms'] for x in steps),peak_bytes=mem,full_peak_bytes=peak,timing_valid=not args.shared_gpu,latent_mse=float((z-full).square().mean()))
                b.save_json(sd/f'{label}.json',row); allrows.append(row)
                for a,d in zip(steps,diag):
                    allsteps.append(dict(sample=sid,method=method,skip_ratio=ratio,**a,**{key:d[key] for key in ('velocity_mse','clean_mse','trajectory_mse')}))
                write_csv(out/'per_sample_metrics.csv',allrows); write_csv(out/'per_step_metrics.csv',allsteps)
                print(json.dumps(row),flush=True)
    b.save_json(out/'DONE.json',dict(samples=args.samples,stage=1))
if __name__=='__main__': main()
