import numpy as np
import torch
from torch import nn

def channels(z):
    return z.reshape(16,21,30,2,52,2).permute(0,3,5,1,2,4).reshape(64,21,30,52)

def features(z,prev,row):
    ds=row["sigma"]-row["previous_sigma"]
    assert ds < 0
    scalars=torch.tensor([row["sigma"],row["progress"],ds],device=z.device,dtype=torch.float32)
    return torch.cat([channels(z.float()),channels((z.float()-prev.float())/ds),
                      scalars[:,None,None,None].expand(3,21,30,52)],0)

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Conv3d(131,16,1)
        self.layers=nn.ModuleList([nn.Sequential(nn.Conv3d(16,16,3,padding=1,groups=16),
                           nn.GELU(),nn.Conv3d(16,16,1)) for _ in range(2)])
        self.output=nn.Conv3d(16,1,1)

    def forward(self,x):
        x=self.input(x)
        for layer in self.layers:
            x=x+layer(x)
        return self.output(x)

def ranks(values):
    flat=np.asarray(values).ravel()
    _,idx,counts=np.unique(flat,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[idx]

def metrics(scores,oracle):
    a,b=np.asarray(scores).ravel(),np.asarray(oracle).ravel()
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    ar,br=ranks(a),ranks(b)
    out={"spearman":float(np.corrcoef(ar,br)[0,1]) if ar.std()>0 and br.std()>0 else None}
    pa=np.argsort(-a,kind="stable")
    pb=np.argsort(-b,kind="stable")
    for p in (10,25,50):
        k=len(a)*p//100
        both=len(np.intersect1d(pa[:k],pb[:k],assume_unique=True))
        out[f"iou_{p}"]=both/(2*k-both) if br.std()>0 else None
    positive=pb[:len(b)//4]
    m=len(positive)
    out["auroc"]=(float((ar[positive].sum()-m*(m+1)/2)/(m*(len(a)-m))) if br.std()>0 else None)
    return out
