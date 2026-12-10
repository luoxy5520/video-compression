"""Rank every allocatable row by a single score; physical frame-zero protection counts inside each quota."""
import math
import numpy as np
import torch
from unittest.mock import patch
from allocation import restore_skipped,spatial_temporal_masks
from refresh import RefreshTrajectory,TOKENS
from post_trajectory import packed,unpack
from settings import secondary_uncond

N=TOKENS
PRED=("pure","fusion")
def sizes(sp,k,full):
    n=sp["n"]
    if sp["family"] in ("B","P1"):
        skip=sp["replay_skip_rows"][k-1]
        return N-skip,N-skip
    w=math.ceil(n*sp["warmup"])
    if k<=w:return N,N
    if k/n<sp["asym_start"]:
        return (N,N) if k in full else (round(.70*N),)*2
    if k in full:return N,round(sp["refresh_core"]*N)
    return round((sp["core"]+sp["middle"])*N),round(sp["core"]*N)

class Ranked(RefreshTrajectory):
    def __init__(self,model,spec,teacher,permissions=None):
        super().__init__(model,spec,teacher,permissions)
        self.arm=spec["arm"]
        assert (self.arm=="oracle")==bool(teacher)
        self.protected=self.ids<1560
        gen=torch.Generator(device=self.ids.device).manual_seed(81437)
        self.tie=self.ids[torch.randperm(N,generator=gen,device=self.ids.device)]
        self.stepsizes=[sizes(spec,k,self.full) for k in range(1,self.n+1)]
        assert all(1560<=u<=c<=N for c,u in self.stepsizes)
        w=math.ceil(self.n*spec["warmup"])
        self.triggers={k for k,(c,u) in enumerate(self.stepsizes,1) if k>=w and c==N}
        self.policy_rows=[]
    def rank(self,k):
        if self.arm=="oracle":
            keys=sorted(self.teacher)
            raw=self.teacher[max([a for a in keys if a<k] or [keys[0]])]
        elif self.arm=="online":
            raw=-(self.stable.float()+self.converged.float())
        else:
            assert self.prediction is not None
            raw=self.prediction
            if self.arm=="fusion":raw=raw-self.stable.float()-self.converged.float()
        ordered=raw.masked_fill(self.protected,torch.inf)[self.tie].argsort(descending=True,stable=True)
        return self.tie[ordered]
    def choose(self):
        k=self.step
        c,u=self.stepsizes[k-1]
        active=torch.ones_like(self.protected)
        both=active.clone()
        if u<N:
            idx=self.rank(k)
            if c<N:active.zero_();active[idx[:c]]=True
            both.zero_();both[idx[:u]]=True
        self.skip=~active
        self.secondary=active&~both
        self.groups=None
        self.recorded.append(self.protected)
        self.policy_rows.append(torch.stack([active,both]))
        self.audit_steps.append(dict(step=k,sigma=self.sigma,scheduled_dense=k in self.full,cond_full=c==N,
            query_cond=c,query_uncond=u,kv_rows=N,skip_rows=N-c,secondary_cond_only=c-u,
            score_arm=self.arm,asymmetric_refresh=c==N and u<N))
    def observe(self,x,v):
        cond=~self.skip
        both=cond & ~self.secondary
        vel=packed(v[0])
        clean=packed(x[0])-self.sigma*vel
        def upd(old,new,ok):
            return new.detach() if old is None else torch.where(ok[:,None],new,old)
        if self.arm in ("online","fusion"):
            prev=clean if self.clean is None else self.clean
            fresh=cond.view(21,30,52)
            ts,tf=.97,.997
            if self.spec["adaptive_thresholds"]:
                known=self.covered&(self.age<8)
                share=((self.stable|self.converged)&known).sum()/known.sum().clamp_min(1)
                ts=ts+.015*(1-share);tf=tf+.002*(1-share)
            s,f=spatial_temporal_masks(clean.view(21,30,52,64),prev.view(21,30,52,64),fresh,self.covered.view_as(fresh),ts=ts,tf=tf,strict_anchors=False)
            self.age=torch.where(cond,0,self.age+1)
            self.stable=torch.where(cond,s.flatten(),self.stable)&(self.age<8)
            self.converged=torch.where(cond,f.flatten(),self.converged)&(self.age<8)
        self.covered|=cond
        self.clean=upd(self.clean,clean,cond)
        self.velocity=upd(self.velocity,vel,cond)
        # A synthetic uncond never overwrites the last real guidance difference.
        self.delta=upd(self.delta,self.cond-self.unc,both)
        if self.arm in PRED:self.observe_prediction(clean,cond)
    def install(self,stack):
        from wan.text2video import FlowUniPCMultistepScheduler as Scheduler
        orig_set,orig_step=Scheduler.set_timesteps,Scheduler.step
        def setup(s,*a,**kw):
            ret=orig_set(s,*a,**kw)
            self.sigmas=s.sigmas.detach().float().cpu().tolist()
            return ret
        def forward(x,t,context,seq_len,**kw):
            b=self.branch
            if b==0:
                self.start=torch.cuda.Event(enable_timing=True);self.start.record()
                self.sigma=self.sigmas[self.step-1];self.choose()
            absent=self.skip if b==0 else self.skip|self.secondary
            output=self.forward_branch(x[0],t,context,b,self.ids[~absent])
            if self.clean is not None:
                if self.sigma>1e-5:
                    held=restore_skipped(packed(x[0]),self.sigma,self.velocity,self.clean,"clean")
                    output=torch.where(self.skip[:,None],held,output)
                if b:
                    fallback=secondary_uncond(self.cond,self.delta,self.spec["secondary_cfg"])
                    output=torch.where(self.secondary[:,None],fallback,output)
            if b==0:self.cond=output
            else:self.unc=output
            self.branch+=1
            return [unpack(output)]
        def advance(s,v,t,x,*a,**kw):
            assert self.branch==2
            self.observe(x,v)
            stop=torch.cuda.Event(enable_timing=True);stop.record()
            self.events.append((self.start,stop));self.step+=1;self.branch=0
            return orig_step(s,v,t,x,*a,**kw)
        stack.enter_context(patch.object(Scheduler,"set_timesteps",setup))
        stack.enter_context(patch.object(Scheduler,"step",advance))
        stack.enter_context(patch.object(self.model,"forward",forward))
    def prediction_audit(self):
        if self.arm not in PRED:return []
        rows=super().prediction_audit()
        for r in rows:
            k=r["step"];a=self.audit_steps[k-1]
            r["cond_observed"]=r.pop("genuine")
            r["joint_observed"]=a["query_uncond"]
            r["guided_proxy_rows"]=r["cond_observed"]-r["joint_observed"]
            r["feature_history"]="solver_guided_clean_at_real_cond"
        return rows
    def save_policy(self,path):
        masks=torch.stack(self.policy_rows).cpu().numpy()
        assert masks.shape==(self.n,2,N) and masks[:,:,:1560].all() and not (masks[:,1]&~masks[:,0]).any()
        assert np.array_equal(masks.sum(axis=-1),self.stepsizes)
        np.savez_compressed(path/"rank_masks.npz",masks=np.packbits(masks,axis=-1))
