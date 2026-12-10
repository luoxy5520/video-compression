"""Reference operators for one bidirectional Wan clip. Q/K cache indices use original token IDs."""
import torch
import math
from torch.nn import functional as F


def restore_skipped(x, sigma, last_velocity, last_clean, rule):
    if rule == "velocity":
        return last_velocity
    if rule != "clean" or sigma <= 0:
        raise ValueError("Clean restoration requires an actual model-evaluation sigma > 0")
    return (x.float() - last_clean.float()) / sigma


def guide(current_cond, last_uncond, last_delta, scale, rule):
    if rule == "stale_uncond":
        return current_cond + (scale-1)*(current_cond-last_uncond)
    if rule == "cached_delta":
        return current_cond + (scale-1)*last_delta
    if rule == "zero_delta":
        return current_cond
    raise ValueError(rule)


def spatial_temporal_masks(clean, previous, fresh, previous_fresh, ts=.97, tf=.997,
                           *, strict_anchors=False, high_rd=None):
    """[latent-frame, height, width, packed-channel]; only genuine estimates vote."""
    anchors = [0,5,10,15,20]
    if clean.shape[0] != 21:
        raise ValueError("Expected 21 latent frames")
    ids = torch.arange(21,device=clean.device)
    left = (ids//5)*5
    right = (left+5).clamp(max=20)
    sim = lambda a,b: F.cosine_similarity(a.float(),b.float(),dim=-1)
    static = (torch.minimum(sim(clean,clean[left]),sim(clean,clean[right])) >= ts)
    static &= fresh & fresh[left] & fresh[right]
    converged = (sim(clean,previous) >= tf) & fresh & previous_fresh
    # A reference frame may not vote for its own spatial similarity.
    # Only two genuine cross-step observations can release a soft anchor.
    static[anchors] = False
    if strict_anchors:
        converged[anchors] = False
    else:
        converged[0] = False
        for a in anchors[1:]:
            neighbors = [a-1] if a == 20 else [a-1,a+1]
            for neighbor in neighbors:
                converged[a] &= fresh[neighbor] & (sim(clean[a],clean[neighbor]) >= ts)
    if high_rd is not None:
        static &= ~high_rd
        converged &= ~high_rd
    return static,converged


def group_context(owner):
    """Original-grid owner for every original KV row, including retained singletons."""
    if owner.ndim != 1 or owner.dtype != torch.long or not owner.numel():
        raise ValueError("Expected a nonempty vector of KV representative IDs")
    representatives, counts = torch.unique(owner, sorted=True, return_counts=True)
    if representatives[0] < 0 or representatives[-1] >= owner.numel():
        raise ValueError("Owner outside original KV grid")
    if not torch.equal(owner[representatives], representatives):
        raise ValueError("A retained representative must own itself")
    return representatives, counts


def add_log_mass(q, k, v, counts):
    """Append log multiplicity after RoPE. Use the original softmax scale."""
    d = q.size(-1)
    if k.size(-1) != d or v.size(-1) != d or counts.shape != (k.size(1),):
        raise ValueError("KV group and head shapes disagree")
    extra = 8 - d % 8
    q = F.pad(q, (0, extra))
    k = F.pad(k, (0, extra))
    v = F.pad(v, (0, extra))
    q[...,d] = 1
    mass = counts.to(torch.float64 if k.dtype == torch.float64 else torch.float32).log()
    k[...,d] = (math.sqrt(d)*mass)[None,:,None]
    return q,k,v,d**-.5


def rotate(x, ids, freqs, height, width):
    c = x.shape[-1]//2
    ft,fy,fx = freqs.split([c-2*(c//3),c//3,c//3],dim=1)
    phase = torch.cat([ft[ids//(height*width)],fy[(ids//width)%height],fx[ids%width]],dim=1)
    z = torch.view_as_complex(x.double().reshape(*x.shape[:-1],-1,2))
    return torch.view_as_real(z*phase[None,:,None,:]).flatten(-2).float()


class LayerKV:
    """One instance per block and per CFG branch; initialize with a real all-active step."""
    def __init__(self):
        self.key = self.value = None

    def attention(self, module, active_x, ids, freqs, grid, flash, *, groups=None,
                  compensate=True):
        f,h,w = grid
        b,s = active_x.shape[:2]
        heads,d = module.num_heads,module.head_dim
        def shape(x):
            return x.reshape(b,s,heads,d)
        q = rotate(shape(module.norm_q(module.q(active_x))),ids,freqs,h,w)
        k = rotate(shape(module.norm_k(module.k(active_x))),ids,freqs,h,w)
        v = shape(module.v(active_x))
        if self.key is None:
            if s != f*h*w or not torch.equal(ids,torch.arange(s,device=ids.device)):
                raise ValueError("First cache fill must cover the complete ordered grid")
            self.key = k.to(v.dtype).contiguous()
            self.value = v.contiguous()
        else:
            self.key.index_copy_(1,ids,k.to(self.key.dtype))
            self.value.index_copy_(1,ids,v)
        keys,vals = self.key,self.value
        flash_options = {}
        if groups is not None:
            context_ids, counts = groups
            keys = keys.index_select(1,context_ids)
            vals = vals.index_select(1,context_ids)
            if compensate:
                q,keys,vals,scale = add_log_mass(q,keys,vals,counts)
                flash_options["softmax_scale"] = scale
        lens = torch.tensor([s],dtype=torch.long) if s==f*h*w and groups is None else None
        a = flash(q=q,k=keys,v=vals,k_lens=lens,window_size=module.window_size,**flash_options)[...,:d]
        return module.o(a.flatten(2))


def grid_ratio(plane, period=16, eps=1e-6):
    """Per-frame grid-edge mean / non-edge mean; plane [frame,y,x] in 8-bit units."""
    p = plane.float()
    dx,dy = torch.diff(p,dim=2).abs(),torch.diff(p,dim=1).abs()
    gx = torch.arange(1,p.shape[2],device=p.device)%period==0
    gy = torch.arange(1,p.shape[1],device=p.device)%period==0
    def mean(x,y):
        return (x.sum((1,2))+y.sum((1,2)))/(x[0].numel()+y[0].numel())
    edge = mean(dx[:,:,gx],dy[:,gy,:])
    interior = mean(dx[:,:,~gx],dy[:,~gy,:])
    return (edge+eps)/(interior+eps)
