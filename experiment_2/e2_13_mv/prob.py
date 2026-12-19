from learn import *
import math,time
P=ROOT/'e16'
P.mkdir(exist_ok=True)
torch.backends.mkldnn.enabled=False
def network():
    return nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,1),nn.SiLU(),nn.Conv2d(32,32,1))
def params(m,x,s):
    d,l=m(x/s).chunk(2,1)
    mu=(x+d*s).clamp(-127,127)
    scale=(s*torch.exp(l.clamp(-7,4))).clamp(.0625,64)
    return mu,scale
def train():
    torch.set_num_threads(2)
    data=torch.from_numpy(np.stack([decode(src(r))[0] for r in rows])).float().transpose(1,2)
    for i,name in enumerate(names):
        torch.manual_seed(2130+i)
        m=network()
        q=data[[groups[r['sample']]!=name for r in rows]]
        x,y=q[:,:-1].flatten(0,1),q[:,1:].flatten(0,1)
        scale=x.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(.25)
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,600)
        for j in range(600):
            k=torch.randint(len(x),(12,))
            h=int(torch.randint(45,())); w=int(torch.randint(89,()))
            a=x[k,:,h:h+16,w:w+16]; b=y[k,:,h:h+16,w:w+16]
            mu,s=params(m,a,scale[k])
            # Straight-through rounding matches the deployed probability grid.
            mu=mu+(mu.round()-mu).detach()
            l=s.log2()*2
            s=2**((l+(l.round()-l).detach())*.5)
            u=(b+.5-mu)/s
            v=(b-.5-mu)/s
            loss=-(nn.functional.logsigmoid(u)+nn.functional.logsigmoid(-v)+torch.log(-torch.expm1(-1/s))).mean()/math.log(2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
            opt.step()
            sch.step()
            if j in (0,599): print(i,name,j,loss.item(),flush=True)
        assert torch.isfinite(loss)
        torch.save(m.state_dict(),P/f'{i}.pt')
if __name__=='__main__': train()
