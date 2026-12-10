"""One training-only, full-map ranking-loss refinement of each outer CPU fold."""
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import cpu_v1_source as base

def fold(ds,sid,variant,folder):
    assert variant=="v2" and not torch.cuda.is_available()
    train=[r for r in ds if r[0]!=sid]
    test=[r for r in ds if r[0]==sid]
    parent=base.OUT/"cpu_models/v1"/sid
    ckpt=torch.load(parent/"joint.pt",weights_only=True,map_location="cpu")
    assert set(ckpt["train_samples"])==set(base.IDS)-{sid}
    model=base.Predictor()
    model.load_state_dict(ckpt["model"])
    center,scale=ckpt["center"],ckpt["scale"]
    ym,ys=ckpt["ymean"],ckpt["ystd"]
    seed=13371+base.IDS.index(sid)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.001)
    losses=[]
    for epoch in range(2):
        total=0.
        for i in rng.permutation(len(train)):
            x,y=train[i][3:5]
            y=((y-ym)/ys).flatten()
            pred=model(((x-center)/scale)[None]).flatten()
            a,b=torch.randint(y.numel(),(2,4096))
            gap=y[a]-y[b]
            w=(gap!=0).float()*(1+gap.abs().clamp(max=4)+(torch.maximum(y[a],y[b])>1).float())
            rank=(F.softplus(-gap.sign()*(pred[a]-pred[b]))*w).sum()/w.sum().clamp_min(1)
            loss=F.smooth_l1_loss(pred,y)+.45*rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=float(loss.detach())
        losses.append(total/len(train))
    dest=folder/sid
    dest.mkdir(exist_ok=True)
    ckpt["model"]=model.eval().state_dict()
    tmp=dest/"joint.tmp"
    torch.save(ckpt,tmp)
    tmp.replace(dest/"joint.pt")
    scores=[]
    with torch.inference_mode():
        for s,n,k,x,y,*_ in test:
            p=model(((x-center)/scale)[None])[0,0].numpy()
            scores.append(dict(sid=s,n=n,k=k,**base.metrics(p,y.numpy())))
    base.write(dest/"joint.json",dict(held_out=sid,train=ckpt["train_samples"],scores=scores,
        seed=seed,losses=losses,device="cpu",train_maps=63,test_maps=9,train_label_sha256=[r[-1] for r in train],
        source_sha256=base.sha(Path(base.__file__)),refinement_sha256=base.sha(Path(__file__)),
        parent_sha256=base.sha(parent/"joint.pt"),checkpoint_sha256=base.sha(dest/"joint.pt"),variant="v2"))
    return scores
