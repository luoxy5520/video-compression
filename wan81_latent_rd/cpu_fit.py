"""CPU-only leave-one-video/category-out training with true schedule features."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from preflight81 import read,write,sha,ROOT
from predictor81 import Predictor,features,metrics

HERE=Path(__file__).resolve().parent
OUT=ROOT/"results"/"latent_rd_training"
IDS=tuple(f"sample_{i:04}" for i in range(0,29,4))


def csvfile(path,rows):
    temp=path.with_suffix(".tmp.csv")
    with temp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def data():
    maps={(r["sample"],r["n"],r["k"]):r for r in read(ROOT/"results/map_inventory.json")}
    ds=[]
    for r in read(ROOT/"results/inputs.json"):
        sid,n,k=r["sample"],r["total"],r["step"]
        assert sid in IDS
        if k==n: continue
        m=maps[sid,n,k]
        assert sha(Path(m["path"]))==m["sha256"]
        z,p=[torch.load(r[key],map_location="cpu",weights_only=True) for key in ("latent","previous_latent")]
        x=features(z,p,r)
        with np.load(m["path"]) as f:
            y=torch.from_numpy(f["oracle"].astype("float32"))
        assert x.shape==(131,21,30,52) and y.shape==(21,30,52) and r["sigma"]<r["previous_sigma"]
        flat=x.flatten(1).double()
        ds.append((sid,n,k,x,y,flat.mean(1),flat.square().mean(1),y.double().mean(),y.double().square().mean(),m["sha256"]))
    assert len(ds)==72 and len({v[0:3] for v in ds})==72
    return ds


def patch(r,rng):
    slices=tuple(slice(a,a+b) for a,b in [(int(rng.integers(0,d-b+1)),b) for d,b in zip((21,30,52),(7,12,14))])
    return r[3][(slice(None),*slices)],r[4][slices]


def fold(ds,sid,variant,folder):
    fit=[r for r in ds if r[0]!=sid]
    test=[r for r in ds if r[0]==sid]
    train_ids=sorted(set(IDS)-{sid})
    assert len(fit)==63 and len(test)==9 and set(r[0] for r in fit)==set(train_ids)
    mean=torch.stack([r[5] for r in fit]).mean(0)
    var=torch.stack([r[6] for r in fit]).mean(0)-mean.square()
    center=mean.float()[:,None,None,None]
    scale=var.clamp_min(1e-12).sqrt().float()[:,None,None,None]
    ym=torch.stack([r[7] for r in fit]).mean().item()
    ys=max(1e-8,(torch.stack([r[8] for r in fit]).mean().item()-ym**2)**.5)
    seed=9201+IDS.index(sid)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=Predictor().cpu()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    losses=[]
    for epoch in range(12):
        perm=rng.permutation(len(fit))
        total=0.
        for j in range(0,len(perm),4):
            batch=[patch(fit[i],rng) for i in perm[j:j+4]]
            x=(torch.stack([a for a,b in batch])-center)/scale
            y=(torch.stack([b for a,b in batch])-ym)/ys
            pred=model(x)[:,0]
            # Crop edges have incomplete spatial/temporal context. Only score the interior.
            y=y[:,2:-2,2:-2,2:-2].reshape(len(batch),-1)
            pred=pred[:,2:-2,2:-2,2:-2].reshape_as(y)
            a,b=torch.randint(y.shape[1],(2,768))
            gap=y[:,a]-y[:,b]
            weight=(gap!=0).float()
            if variant=="v2":
                # Emphasize missed high-risk regions and meaningful rank inversions.
                weight*=1+gap.abs().clamp(max=4)+(torch.maximum(y[:,a],y[:,b])>1).float()
            ranking=(F.softplus(-gap.sign()*(pred[:,a]-pred[:,b]))*weight).sum()/weight.sum().clamp_min(1)
            loss=F.smooth_l1_loss(pred,y)+(.45 if variant=="v2" else .10)*ranking
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=float(loss.detach())
        losses.append(total/((len(fit)+3)//4))
    model.eval()
    dest=folder/sid
    dest.mkdir(exist_ok=True)
    ckpt=dest/"joint.pt"
    tmp=ckpt.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),center=center,scale=scale,train_samples=train_ids,ymean=ym,ystd=ys),tmp)
    tmp.replace(ckpt)
    scores=[]
    with torch.inference_mode():
        for s,n,k,x,y,*_ in test:
            score=model(((x-center)/scale)[None])[0,0].numpy()
            scores.append(dict(sid=s,n=n,k=k,**metrics(score,y.numpy())))
    write(dest/"joint.json",dict(held_out=sid,train=train_ids,train_maps=63,test_maps=9,seed=seed,
        source_sha256=sha(Path(__file__)),checkpoint_sha256=sha(ckpt),scores=scores,losses=losses,
        train_label_sha256=[r[-1] for r in fit],normalization="training maps only",device="cpu",variant=variant))
    return scores


def main(variant,trainer=fold):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    folder=OUT/"cpu_models"/variant
    folder.mkdir(parents=True,exist_ok=True)
    ds=data()
    scores=[]
    for sid in IDS:
        start=time.monotonic()
        p=folder/sid/"joint.json"
        if p.exists():
            cached=read(p)
            assert cached["refinement_sha256"]==sha(Path(__file__).with_name("cpu_refine.py")) and cached["checkpoint_sha256"]==sha(p.parent/"joint.pt")
            scores.extend(cached["scores"])
        else:
            scores.extend(trainer(ds,sid,variant,folder))
        print("CPU_FOLD",sid,round(time.monotonic()-start,2),flush=True)
    summary=[]
    for n in (20,30,50,"joint"):
        pool=[r for r in scores if n=="joint" or r["n"]==n]
        row={"schedule":n,"held_out_classes":8,"maps":len(pool)}
        for metric in ("spearman","iou_10","iou_25","iou_50","auroc"):
            vals=[[r[metric] for r in pool if r["sid"]==sid and r[metric] is not None] for sid in IDS]
            valid=[np.mean(v) for v in vals if v]
            row[metric]=float(np.mean(valid)) if valid else None
        summary.append(row)
    csvfile(folder/"per_map.csv",scores)
    csvfile(folder/"summary.csv",summary)
    write(folder/"complete.json",dict(device="cpu",visible_devices="",folds=8,maps=len(scores),summary=summary,
          cpu_affinity=sorted(os.sched_getaffinity(0)),variant=variant))
    print("CPU_FOLDS_COMPLETE",variant,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="v1":
        from cpu_v1_source import main as initial_fit
        initial_fit("v1")
    elif sys.argv[1]=="v2":
        from cpu_refine import fold as full_map_refinement
        main("v2",full_map_refinement)
    else:
        raise ValueError(sys.argv[1])
