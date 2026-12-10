"""Token-level PreSTP decisions and optional Chunk-AR boundary hooks."""
import torch
from torch.nn import functional as F
def percentile(x):
    flat=x.flatten().float()
    values=torch.sort(flat).values
    lo=torch.searchsorted(values,flat)
    hi=torch.searchsorted(values,flat,right=True)-1
    return ((lo+hi)*.5/max(1,len(flat)-1)).reshape_as(x)
def thresholds(p,ts,tf,strength):
    a,b={"off":(0.,0.),"mild":(.07,.012),"strong":(.14,.024)}[strength]
    return (ts+a*(p-.5)).clamp(.88,.9995),(tf+b*(p-.5)).clamp(.975,.99995)
def similarities(clean,previous):
    l=torch.arange(21,device=clean.device)//5*5
    r=(l+5).clamp(max=20)
    sim=lambda a,b:F.cosine_similarity(a.float(),b.float(),dim=-1)
    return torch.minimum(sim(clean,clean[l]),sim(clean,clean[r])),sim(clean,previous),l,r
def vote(clean,previous,fresh,covered,ts,tf):
    cs,cf,l,r=similarities(clean,previous)
    ms=(cs>=ts)&fresh&fresh[l]&fresh[r]
    mf=(cf>=tf)&fresh&covered
    anchors=(0,5,10,15,20)
    ms[list(anchors)]=False
    mf[0]=False
    for i in anchors[1:]:
        for j in ((i-1,i+1) if i<20 else (19,)):
            bound=ts if isinstance(ts,float) else ts[i]
            mf[i]&=fresh[j]&(F.cosine_similarity(clean[i].float(),clean[j].float(),dim=-1)>=bound)
    return ms.flatten(),mf.flatten()
def refine_survivors(active,protected,risk,fraction,tie):
    candidates=tie[(active&~protected)[tie]]
    k=round(len(candidates)*fraction)
    new=active.clone()
    if k:new[candidates[risk[candidates].argsort(stable=True)[:k]]]=False
    return new
def defer_refresh(age,risk,drift,skipped):
    if age<3:return True
    if age>=5 or not skipped.any():return False
    return bool((torch.quantile(risk[skipped].float(),.9)<.65)&(torch.quantile(drift[skipped].float(),.9)<.15))
def ar_feature_delta(clean,previous_step,delta_sigma,previous_chunk=None):
    if previous_step is None:
        if previous_chunk is None:raise ValueError("First chunk requires a real prior observation or a dense bootstrap")
        return clean-previous_chunk
    if delta_sigma is None or delta_sigma==0:raise ValueError("A true nonzero sigma interval is required")
    return (clean-previous_step)/delta_sigma
def update_memory(kv_layers,position_ids,score,keep_fraction,protected):
    """Invoke once at chunk end. KV tensors use [..., sequence, head_dim]. Preserve RoPE positions."""
    if not 0<keep_fraction<=1:raise ValueError("Invalid keep fraction")
    n=position_ids.numel()
    assert n==score.numel()==protected.numel() and all(k.shape[-2]==v.shape[-2]==n for k,v in kv_layers)
    k=max(int(protected.sum()),round(n*keep_fraction))
    ids=score.flatten().masked_fill(protected.flatten(),torch.inf).argsort(descending=True,stable=True)[:k].sort().values
    return [(a.index_select(-2,ids).contiguous(),b.index_select(-2,ids).contiguous()) for a,b in kv_layers],position_ids.index_select(0,ids)
