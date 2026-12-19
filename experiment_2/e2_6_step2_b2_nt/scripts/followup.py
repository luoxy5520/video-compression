"""Run one phase on assigned historical development samples."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

from run_stage1 import b, patch, torch, np, ROOT, PROJECT

# last step full, protect first slice, refresh period
POLICIES = [(0,0,0),(1,0,0),(0,1,0),(0,0,3),(1,1,0),(1,1,3),(1,1,4)]
OUT = ROOT / 'followup'


def active_step(k, policy):
    last, _, period = policy
    return k >= 10 and not (last and k == 20 or period and (k-9)%period == 0)


def offline_skips(hist, policy, ratio, random=False):
    cache = hist[8].cuda().clone()
    masks = {}
    for k in range(10,21):
        current = hist[k-1].cuda()
        if active_step(k,policy):
            score = (current-cache).norm(dim=-1)
            if random:
                score = torch.rand(7800,generator=torch.Generator().manual_seed(1031*k)).cuda()
            skip = select(score,policy,ratio)
            masks[k] = skip
            old = cache[skip]
            cache = current.clone()
            cache[skip] = old
        else:
            cache = current.clone()
    return masks


def select(score,policy,ratio):
    if policy[1]:
        score[:1560] = float('inf')
    return score.topk(round(7800*ratio),largest=False).indices


@torch.no_grad()
def run(runner,seed,cc,cu,policy,method,ratio,offline,profiler=None,scores=None):
    s = b.make_scheduler()
    gen = torch.Generator(device='cuda').manual_seed(seed)
    z = torch.randn((16,5,60,104),device='cuda',generator=gen)[None]
    kc,ku = [None]*30,[None]*30
    pc=pu=previous_x=last=previous=last_sigma=prev_sigma=None
    times=[]; masks={}; costs=[]
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast('cuda',dtype=torch.bfloat16):
        for i,t in enumerate(s.timesteps):
            k=i+1
            torch.cuda.synchronize(); begin=time.perf_counter()
            idx=None
            xt=patch(z[0]) if method in ('H1','H1n','H3') else None
            sigma=float(s.sigmas[i])
            if active_step(k,policy):
                if method in ('oracle','random'):
                    skip=offline[k]
                else:
                    score=(xt-previous_x).norm(dim=-1) if method=='H3' else (last-previous).norm(dim=-1)
                    if method=='H1n':
                        score=score/(last_sigma-prev_sigma).abs().clamp_min(1e-8)
                    if scores is not None: scores[k]=score
                    skip=select(score,policy,ratio)
                mask=torch.ones(7800,dtype=torch.bool,device='cuda')
                mask[skip]=False
                idx=mask.nonzero().flatten()
                masks[k]=skip
            costs.append(7800 if idx is None else idx.numel())
            vc,pc=runner.forward_step(z[0],t[None],cc,idx,'reuse_kv',pc,kc if k>=9 else None)
            vu,pu=runner.forward_step(z[0],t[None],cu,idx,'reuse_kv',pu,ku if k>=9 else None)
            v=vu+6*(vc-vu)
            if method in ('H1','H1n','H2'):
                value=patch(v) if method=='H2' else xt-sigma*patch(v)
                if last is None:
                    last=value.clone(); previous=value.clone()
                    last_sigma=torch.full((7800,),sigma,device='cuda'); prev_sigma=last_sigma.clone()
                else:
                    take=slice(None) if idx is None else idx
                    previous[take]=last[take]; last[take]=value[take]
                    prev_sigma[take]=last_sigma[take]; last_sigma[take]=sigma
            previous_x=xt if method=='H3' else None
            z=s.step(v[None],t,z,return_dict=False,generator=gen)[0]
            torch.cuda.synchronize(); times.append(1000*(time.perf_counter()-begin))
            if profiler is not None: profiler.step()
    return z.cpu(),times,costs,{k:v.cpu().numpy() for k,v in masks.items()},torch.cuda.max_memory_allocated()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',type=int); p.add_argument('samples',nargs='+')
    p.add_argument('--policy',type=int,default=0);p.add_argument('--winner',default='H3');p.add_argument('--ratio',type=float,default=.15)
    a=p.parse_args(); torch.set_num_threads(4)
    records=json.loads((PROJECT/'experiment_2/dataset_manifest.json').read_text())['records']
    records=[r for r in records if r['role']=='historical_development' and Path(r['path']).parent.name in a.samples]
    assert len(records)==len(a.samples)
    pipe=b.WanT2V(b.WAN_CONFIGS['t2v-1.3B'],'/mnt/data_hdd/models/Wan2.1-T2V-1.3B',t5_cpu=False)
    runner=b.SparseWanRunner(pipe.model); ev=b.QualityEvaluator(pipe.vae)
    pipe.text_encoder.model.cuda(); uraw=pipe.text_encoder([pipe.sample_neg_prompt],pipe.device);pipe.text_encoder.model.cpu()
    for r in records:
        sid=Path(r['path']).parent.name; out=OUT/f'stage{a.phase}'/sid;out.mkdir(parents=True,exist_ok=True)
        torch.cuda.synchronize(); text_start=time.perf_counter()
        pipe.model.cpu();torch.cuda.empty_cache();pipe.text_encoder.model.cuda()
        craw=pipe.text_encoder([r['prompt']],pipe.device);pipe.text_encoder.model.cpu();torch.cuda.empty_cache();pipe.model.cuda()
        with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.bfloat16):
            cc=runner.encode_context(craw);cu=runner.encode_context(uraw)
        torch.cuda.synchronize(); text_ms=(time.perf_counter()-text_start)*1000
        args=(runner,r['seed'],cc,cu)
        b.run_trajectory(*args)
        full,tfull,hist=b.run_trajectory(*args,record_v=True);ref=ev.decode(full)
        configs=[]
        if a.phase==2:
            configs=[(f'P{i}',policy,'oracle',.30) for i,policy in enumerate(POLICIES)]
            for n in sorted({sum(active_step(k,pol) for k in range(10,21)) for pol in POLICIES}):
                if n<11: configs.append((f'budget{n}',POLICIES[0],'oracle',.30*n/11))
            # All ablations inherit the same original oracle ranking. Protected skips are replaced
            # by next eligible tokens so all sparse steps have the same budget.
        elif a.phase==3:
            configs=[(m,POLICIES[a.policy],m,.15) for m in ('oracle','random','H1','H1n','H2','H3')]
        elif a.phase==5:
            configs=[(m,POLICIES[a.policy],m,a.ratio) for m in ('oracle',a.winner)]
        else:
            configs=[(f'{m}_{ratio}_{rep}',POLICIES[a.policy],m,ratio) for ratio in (.10,.15,.20) for rep in range(3) for m in (a.winner,'full')]
        for label,pol,m,ratio in configs:
            path=out/(label+'.json')
            if path.exists():continue
            if a.phase==4 and sid=='sample_1004' and label==f'{a.winner}_0.15_2':
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],schedule=torch.profiler.schedule(wait=9,warmup=0,active=1,repeat=1)) as prof:
                    run(*args,pol,m,ratio,{},prof)
                (out/'profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=60))
                device_events=[e for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA]
                (out/'gpu_event_count.txt').write_text(str(len(device_events)))

            offline=offline_skips(hist,pol,ratio,random=m=='random') if m in ('random','oracle') or a.phase==3 else {}
            if a.phase==2 and label.startswith('P'):
                # Freeze baseline oracle scores even across full refreshes.
                cache=hist[8].cuda().clone()
                for k in range(10,21):
                    cur=hist[k-1].cuda();score=(cur-cache).norm(dim=-1)
                    base=select(score.clone(),POLICIES[0],ratio); old=cache[base];cache=cur.clone();cache[base]=old
                    if active_step(k,pol):offline[k]=select(score,pol,ratio)
            scores={} if a.phase==3 else None
            if m=='full':
                z,tm,_=b.run_trajectory(*args);times=tm['step_ms'];cost=[7800]*20; masks={};mem=None
            else:z,times,cost,masks,mem=run(*args,pol,m,ratio,offline,scores=scores)
            torch.cuda.synchronize(); decode_start=time.perf_counter()
            image=ev.decode(z); decode_ms=(time.perf_counter()-decode_start)*1000
            quality=ev.compare(ref,image)
            overlap=[len(np.intersect1d(ids,offline[k].cpu().numpy()))/len(ids) for k,ids in masks.items()] if a.phase==3 and m!='random' else []
            if a.phase==3:
                true_oracle=offline_skips(hist,pol,ratio)
                overlap=[len(np.intersect1d(ids,true_oracle[k].cpu().numpy()))/len(ids) for k,ids in masks.items()]
                from scipy.stats import spearmanr
                diagnostic=[]
                cached=hist[8].clone()
                for k in range(10,21):
                    if k not in masks:
                        cached=hist[k-1].clone()
                        continue
                    err=(hist[k-1]-cached).norm(dim=-1).numpy()
                    eligible=np.arange(1560 if pol[1] else 0,7800)
                    skipped=masks[k]
                    cutoff=np.quantile(err[eligible],.9)
                    item=dict(step=k,oracle_iou=overlap[len(diagnostic)]/(2-overlap[len(diagnostic)]),
                              high_error_fraction=float((err[skipped]>=cutoff).mean()),
                              skip_error_quantiles=np.quantile(err[skipped],[0,.5,.9,1]).tolist(),
                              slice_skip_rates=(np.bincount(skipped//1560,minlength=5)/1560).tolist())
                    if k in scores:
                        item['spearman']=float(spearmanr(scores[k].cpu().numpy()[eligible],err[eligible]).statistic)
                    diagnostic.append(item)
                    nxt=hist[k-1].clone(); nxt[skipped]=cached[skipped]; cached=nxt
                b.save_json(out/(label+'_diagnostics.dat'),diagnostic)
                np.savez_compressed(out/(label+'_skips.npz'),**{str(k):v for k,v in masks.items()})
            row=dict(sample=sid,label=label,method=m,policy=pol,ratio=ratio,ms=sum(times),step_ms=times,active=cost,peak=mem,overlap=overlap,latent_mse=float((z-full).square().mean()),full_ms=tfull['denoising_ms'],text_ms=text_ms,decode_ms=decode_ms,**quality)
            b.save_json(path,row);print(sid,label,quality['lpips'],flush=True)

if __name__=='__main__':main()
