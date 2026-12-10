import math
from unittest.mock import patch
import numpy as np
import torch
from rank_policy import Ranked,N
from refresh import RefreshTrajectory
from post_trajectory import packed,unpack
from allocation import restore_skipped
from prestp_v2_booster import percentile,thresholds,vote,refine_survivors,defer_refresh
class StagePolicy(Ranked):
    def __init__(self,model,spec,teacher,permissions=None):
        RefreshTrajectory.__init__(self,model,spec,teacher,permissions)
        self.arm=spec["arm"]
        assert bool(teacher)==(self.arm=="oracle")
        self.protected=self.ids<1560
        gen=torch.Generator(device=self.ids.device).manual_seed(81437)
        self.tie=self.ids[torch.randperm(N,generator=gen,device=self.ids.device)]
        self.warm=math.ceil(self.n*spec["warmup"])
        self.last_full=self.warm
        self.last_joint=torch.zeros_like(self.ids)
        self.allowed=torch.ones_like(self.protected)
        self.unlocked=torch.zeros_like(self.protected)
        self.full_clean=None
        self.risk=None
        self.policy_rows=[]
        self.triggers=set()
        self.stepsizes=[]
        self.drifts=None
    def ranked_masks(self,c,u):
        idx=self.rank(self.step)
        active=torch.zeros_like(self.protected);active[idx[:c]]=True
        joint=torch.zeros_like(active);joint[idx[:u]]=True
        if self.spec["mode"]=="lock" and self.step/self.n>=.50 and c<N:
            eligible=idx[(self.allowed|self.unlocked|self.protected)[idx]&active[idx]]
            joint.zero_();joint[eligible[:u]]=True
            self.allowed=joint.clone();self.unlocked.zero_()
        return active,joint
    def choose(self):
        k=self.step;sp=self.spec;mode=sp["mode"]
        rec=sp.get("replay")
        full=k<=self.warm or k==self.n or k-self.last_full>=sp["period"]
        if rec is not None:full=rec[k-1][2]
        elif full and mode=="ab" and self.warm<k<self.n and k-self.last_full>=3:
            skip=self.skip
            inferred=(self.current-self.clean)/max(self.sigma,1e-7)
            drift=(inferred-self.velocity).norm(dim=1)/self.velocity.norm(dim=1).clamp_min(.01)
            full=not defer_refresh(k-self.last_full,self.risk,drift,skip)
        if full:self.last_full=k
        if full:
            active=torch.ones_like(self.protected);joint=active.clone()
        elif rec is not None:
            c,u,_=rec[k-1];active,joint=self.ranked_masks(c,u)
        elif mode in ("natural","spatial","ab","survivor","adaptive"):
            active=~(self.stable|self.converged)|self.protected
            if mode=="survivor":active=refine_survivors(active,self.protected,self.prediction,sp["q"],self.tie)
            if mode=="adaptive" and int(active.sum())<math.ceil(.10*N):
                core,_=self.ranked_masks(math.ceil(.10*N),0)
                active|=core
            joint=active.clone()
        elif mode in ("anchor","lock","tail"):
            if mode=="tail":
                c=round(sp["active"]*N);u=0 if k/self.n>.70 else c
            elif k/self.n<.50:
                c=u=round(sp["active"]*N)
            else:
                c=round(sp["active"]*N);u=round(.10*N)
            active,joint=self.ranked_masks(c,u)
        else:
            c=round(sp["active"]*N);active,joint=self.ranked_masks(c,c)
        self.is_full=full
        if full and k>=self.warm:self.triggers.add(k)
        self.skip=~active;self.secondary=active&~joint;self.groups=None
        c,u=int(active.sum()),int(joint.sum())
        self.stepsizes.append((c,u));self.recorded.append(self.protected);self.policy_rows.append(torch.stack([active,joint]))
        self.audit_steps.append(dict(step=k,sigma=self.sigma,scheduled_dense=full,cond_full=c==N,query_cond=c,query_uncond=u,kv_rows=N,skip_rows=N-c,secondary_cond_only=c-u,asymmetric_refresh=False,score_arm=self.arm,refresh_gap=k-self.last_full))
    def observe(self,x,v):
        active=~self.skip;joint=active&~self.secondary
        vel=packed(v[0]);clean=packed(x[0])-self.sigma*vel
        prev=clean if self.clean is None else self.clean
        sp=self.spec
        if self.arm in ("pure","fusion"):
            self.observe_prediction(clean,active)
            if self.step in self.triggers:self.risk=percentile(self.prediction)
        if self.arm in ("fusion","online"):
            ts,tf=sp["ts"],sp["tf"]
            if self.risk is not None and sp["mode"] in ("spatial","ab") and sp.get("replay") is None:
                ts,tf=thresholds(self.risk.view(21,30,52),ts,tf,sp["strength"])
            s,f=vote(clean.view(21,30,52,64),prev.view(21,30,52,64),active.view(21,30,52),self.covered.view(21,30,52),ts,tf)
            self.age=torch.where(active,0,self.age+1)
            self.stable=torch.where(active,s,self.stable)&(self.age<8)
            self.converged=torch.where(active,f,self.converged)&(self.age<8)
        if sp["mode"]=="lock" and self.is_full:
            if self.full_clean is not None:
                mag=(clean-self.full_clean).norm(dim=1)
                self.unlocked=mag>torch.quantile(mag,.90)
            self.full_clean=clean.detach()
        def update(old,new,where):
            return new.detach() if old is None else torch.where(where[:,None],new,old)
        self.covered|=active
        self.clean=update(self.clean,clean,active);self.velocity=update(self.velocity,vel,active)
        self.delta=update(self.delta,self.cond-self.unc,joint)
        self.last_joint=torch.where(joint,self.step,self.last_joint)
    def install(self,stack):
        from wan.text2video import FlowUniPCMultistepScheduler as Scheduler
        setup_orig,step_orig=Scheduler.set_timesteps,Scheduler.step
        def setup(s,*a,**kw):
            out=setup_orig(s,*a,**kw);self.sigmas=s.sigmas.detach().float().cpu().tolist();return out
        def forward(x,t,context,seq_len,**kw):
            b=self.branch
            if b==0:
                self.start=torch.cuda.Event(enable_timing=True);self.start.record()
                self.sigma=self.sigmas[self.step-1];self.current=packed(x[0]);self.choose()
            active=~self.skip if not b else ~(self.skip|self.secondary)
            if b and self.stepsizes[-1][1]==0:
                out=self.cond
                self.shapes.append((self.step,b,0,N))
            else:out=self.forward_branch(x[0],t,context,b,self.ids[active])
            if self.clean is not None:
                held=restore_skipped(self.current,self.sigma,self.velocity,self.clean,"clean")
                out=torch.where(self.skip[:,None],held,out)
                if b:
                    decay=(self.spec["gamma"]**(self.step-self.last_joint).float())[:,None]
                    out=torch.where(self.secondary[:,None],self.cond-decay*self.delta,out)
            if b:self.unc=out
            else:self.cond=out
            self.branch+=1
            return [unpack(out)]
        def advance(s,v,t,x,*a,**kw):
            assert self.branch==2
            self.observe(x,v)
            end=torch.cuda.Event(enable_timing=True);end.record();self.events.append((self.start,end))
            self.branch=0;self.step+=1
            return step_orig(s,v,t,x,*a,**kw)
        for obj,name,fn in ((Scheduler,"set_timesteps",setup),(Scheduler,"step",advance),(self.model,"forward",forward)):
            stack.enter_context(patch.object(obj,name,fn))
    def save_policy(self,path):
        masks=torch.stack(self.policy_rows).cpu().numpy()
        assert masks[:,0,:1560].all() and not (masks[:,1]&~masks[:,0]).any() and np.array_equal(masks.sum(-1),self.stepsizes)
        np.savez_compressed(path/"rank_masks.npz",masks=np.packbits(masks,axis=-1))
