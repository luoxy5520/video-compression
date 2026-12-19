from test_mv import ROOT,decode,compress,transform,MODES,np,csv,step_for,struct,Path,tempfile
import torch, hashlib
from torch import nn
torch.set_num_threads(1)
D=ROOT/'e1'
D.mkdir(exist_ok=True)
groups=dict(list(csv.reader(open(ROOT/'folds.csv')))[1:])
names=sorted(set(groups.values()))
rows=list(csv.DictReader(open(ROOT/'mv.csv')))
def src(r):
    return ROOT.parent/'e2_11_rans'/'results'/r['sample']/(r['budget']+'.bin')
def net():
    return nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,1))
def train():
    assert len(rows)==90 and len(names)==6
    torch.backends.cudnn.deterministic=True
    q=torch.from_numpy(np.stack([decode(src(r))[0] for r in rows])).float().cuda().transpose(1,2)
    print(torch.cuda.get_device_name(),q.shape,flush=True)
    for i,name in enumerate(names):
        torch.manual_seed(2130+i)
        x=q[[groups[r['sample']]!=name for r in rows]]
        a,b=x[:,:-1].flatten(0,1),x[:,1:].flatten(0,1)
        scale=a.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(.5)
        m=net().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,600)
        for j in range(600):
            k=torch.randint(len(a),(12,),device='cuda')
            s=scale[k]
            err=(a[k]-b[k])/s+m(a[k]/s)
            loss=err.abs().mean()+err.diff(dim=-1).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if j in (0,599): print(i,name,j,loss.item(),flush=True)
        torch.save(m.cpu().state_dict(),D/f'{i}.pt')
if __name__=='__main__':
    train()
