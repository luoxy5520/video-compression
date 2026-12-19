from learn import *
import os,time

def bits(x):
    # Per-slice/channel linear soft counts over circular int8 alphabet.
    v=torch.cat((x[...,:1],x.diff(dim=-1)),dim=-1).flatten(2)
    lo=v.floor()
    f=v-lo
    j=lo.long()%256
    h=v.new_full((*v.shape[:2],256),1e-5)
    h.scatter_add_(2,j,1-f)
    h.scatter_add_(2,(j+1)%256,f)
    p=h/h.sum(-1,keepdim=True)
    return -(p*p.log2()).sum(-1).mean()

device=os.environ.get('DEVICE','cpu')
torch.set_num_threads(3 if device=='cpu' else 1)
torch.backends.cudnn.deterministic=True
q=torch.from_numpy(np.stack([decode(src(r))[0] for r in rows])).float().to(device).transpose(1,2)
assert len(rows)==90 and len(names)==6
for i,name in enumerate(names):
    x=q[[groups[r['sample']]!=name for r in rows]]
    a,b=x[:,:-1].flatten(0,1),x[:,1:].flatten(0,1)
    scale=a.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(.5)
    for target in (['rate','control'] if device=='cpu' else ['rate']):
        start=time.time()
        d=ROOT/'e15'/target
        d.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(2130+i)
        m=net().to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,600)
        for j in range(600):
            k=torch.randint(len(a),(12,),device=device)
            s=scale[k]
            delta=m(a[k]/s)
            if target=='rate':
                loss=bits(b[k]-(a[k]+delta*s).clamp(-127,127))
            else:
                err=(a[k]-b[k])/s+delta
                loss=err.abs().mean()+err.diff(dim=-1).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if j in (0,99,599): print(device,i,name,target,j,loss.item(),time.time()-start,flush=True)
        assert torch.isfinite(loss)
        torch.save(m.cpu().state_dict(),d/f'{i}.pt')
