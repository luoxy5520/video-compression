import torch
from allocation import LayerKV, group_context
from frozen_helpers import sdpa
from schedule_policy import dense_calls

def packed(z):
    return z.reshape(16,21,30,2,52,2).permute(1,2,4,3,5,0).reshape(32760,64)

def unpack(z):
    return z.reshape(21,30,52,2,2,16).permute(5,0,1,3,2,4).reshape(16,21,60,104)

class Trajectory:
    def __init__(self,model,spec,teacher,permissions=None):
        self.model=model
        self.spec=spec
        self.teacher=teacher
        self.permissions=permissions
        self.recorded=[]
        self.n=spec["n"]
        self.full=set(dense_calls(self.n,spec["warmup"],spec["period"]))
        self.ids=torch.arange(32760,device="cuda")
        self.blocks=[[LayerKV() for _ in model.blocks] for _ in range(2)]
        self.step=1
        self.branch=0
        self.events=[]
        self.shapes=[]
        self.release=torch.zeros(32760,dtype=torch.bool,device="cuda")
        self.stable=self.release.clone()
        self.converged=self.release.clone()
        self.velocity=self.clean=self.delta=self.last_u=self.prior=None
        self.covered=torch.zeros_like(self.release)
        self.age=torch.zeros_like(self.ids)
        self.guide_age=self.age.clone()
        self.prediction=None
        self.elapsed_forward=0.
        self.dense_elapsed=[]
        self.audit_steps=[]

    def forward_branch(self,latent,t,context,branch,active):
        from wan.modules import model as wan_model
        model=self.model
        if model.freqs.device!=latent.device:
            model.freqs=model.freqs.to(latent.device)
        emb=model.patch_embedding(latent[None]).flatten(2).transpose(1,2)
        merge=self.spec["mechanism"]=="hard_merge" and self.step not in self.full
        clusters=None
        if merge:
            cells=self.ids.reshape(21,15,2,26,2).permute(0,1,3,2,4).reshape(-1,4)
            # Rank whole cells to avoid partitioning a merged group.
            p=self.teacher[max([j for j in self.teacher if j<self.step] or [min(self.teacher)])]
            can=(self.ids//1560!=0)
            permit=self.recorded[-1]
            can &= (self.ids//1560%5!=0) | (permit & (p<torch.quantile(p,.95)))
            valid=can[cells].all(1)
            score=p[cells].mean(1).masked_fill(~valid,torch.inf)
            indices=score.argsort(stable=True)[:round(len(cells)*min(1.,self.spec["fraction"]*4/3))]
            clusters=cells[indices[valid[indices]]]
            keep=torch.ones_like(can)
            keep[clusters.flatten()]=False
            single=self.ids[keep]
            active=torch.cat([single,clusters[:,0]])
            emb=torch.cat([emb[:,single],emb[:,clusters].mean(2)],1)
        else:
            emb=emb.index_select(1,active)
        with torch.autocast("cuda",enabled=False):
            e=model.time_embedding(wan_model.sinusoidal_embedding_1d(model.freq_dim,t).float())
            e0=model.time_projection(e).unflatten(1,(6,model.dim))
        c=context[0]
        ctx=model.text_embedding(torch.cat([c,c.new_zeros(model.text_len-c.size(0),c.size(1))])[None])
        x=emb
        for i,block in enumerate(model.blocks):
            with torch.autocast("cuda",enabled=False):
                mod=(block.modulation+e0).chunk(6,dim=1)
            u=block.norm1(x).float()*(1+mod[1])+mod[0]
            groups=(active,torch.ones_like(active)) if merge else self.groups
            y=self.blocks[branch][i].attention(block.self_attn,u,active,model.freqs,(21,30,52),sdpa,
                                                groups=groups,compensate=not merge)
            with torch.autocast("cuda",enabled=False):
                x=x+y*mod[2]
            x=x+block.cross_attn(block.norm3(x),ctx,None)
            y=block.ffn(block.norm2(x).float()*(1+mod[4])+mod[3])
            with torch.autocast("cuda",enabled=False):
                x=x+y*mod[5]
        vals=model.head(x,e)[0].float()
        res=vals.new_zeros(32760,64)
        res[active]=vals
        if merge:
            res[clusters]=vals[len(single):,None,:]
        self.shapes.append((self.step,branch,len(active),len(groups[0]) if groups is not None else 32760))
        # Wan's unpatchify uses einsum under generation autocast. A pure FP32
        # permutation has the same indexing but bypasses the native output rounding.
        grid=torch.tensor([[21,30,52]],dtype=torch.long)
        return packed(model.unpatchify(res[None],grid)[0].float())
