"""E1.7 frozen E1.5 predictor, train conditional logistic scales on the actual symbols."""
from code_prob import *
import sys
D17=ROOT/'e17'
D17.mkdir(exist_ok=True)
def weights(i):
    return ROOT/'e15'/'rate'/f'{i}.pt'
def predictor(i):
    model=net()
    model.load_state_dict(torch.load(weights(i),map_location='cpu',weights_only=True))
    return model.eval()
def scale_net():
    return nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,1))
def rms(x):
    return x.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(.5)
@torch.no_grad()
def predict(m,x):
    s=rms(x)
    return (x+m(x/s)*s).round().clamp(-127,127)
def scales(m,x):
    s=rms(x)
    l=(2*(m(x/s)+s.log2())).clamp(-8,12)
    return l+(l.round()-l).detach()
def mapped(q,p,j):
    z=q if j==3 else q-p
    if j!=1: z=torch.cat((z[...,:1],z.diff(dim=-1)),dim=-1)
    return (z+128)%256-128
def train():
    torch.backends.cudnn.deterministic=True
    data=torch.from_numpy(np.stack([decode(src(r))[0] for r in rows])).float().transpose(1,2)
    for i,name in enumerate(names):
        q=data[[groups[r['sample']]!=name for r in rows]]
        a,b=q[:,:-1].flatten(0,1),q[:,1:].flatten(0,1)
        p=torch.cat([predict(predictor(i),x) for x in a.split(1)])
        for j in (1,2,3):
            torch.manual_seed(2130+i)
            x,y=a.cuda(),mapped(b,p,j).cuda()
            m=scale_net().cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,600)
            for step in range(600):
                k=torch.randint(len(x),(12,),device='cuda')
                s=2**(scales(m,x[k])*.5)
                u,v=(y[k]+.5)/s,(y[k]-.5)/s
                loss=-(nn.functional.logsigmoid(u)+nn.functional.logsigmoid(-v)+torch.log(-torch.expm1(-1/s))).mean()/math.log(2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            assert torch.isfinite(loss)
            torch.save(m.cpu().state_dict(),D17/f'{i}_{j}.pt')
            print(name,j,loss.item(),flush=True)

edges=np.arange(-127.5,127.5)[None,:]/(2.**(np.arange(-8,13)[:,None]/2))
cdf=1/(1+np.exp(np.clip(-edges,-60,60)))
TBL=tables(quant(np.diff(cdf,axis=1,prepend=0.,append=1.)))
def models(i,j):
    path=D17/f'{i}_{j}.pt'
    m=scale_net()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    h=hashlib.sha256(path.read_bytes()+(weights(i).read_bytes() if j!=3 else b'')).digest()[:8]
    return m.eval(),predictor(i) if j!=3 else None,h
@torch.no_grad()
def ctx(m,pm,prev):
    x=torch.tensor(prev,dtype=torch.float32)[None]
    return (scales(m,x)+8).int().flatten().tolist(),predict(pm,x)[0].numpy().astype('i1') if pm else 0
def encode(q,data,i,j,model):
    m,pm,h=model
    blobs=[static(transform(q,'space_x')[:,0])]
    for t in range(1,5):
        idx,p=ctx(m,pm,q[:,t-1])
        z=q[:,t]-p
        if j!=1: z[...,1:]=np.diff(z,axis=-1)
        v=(z.astype('i2')+128).ravel().tolist()
        blobs.append(RansEncoder().encode_with_indexes(v,idx,*TBL))
    return b'E217'+bytes([i,j])+h+data[6:78]+struct.pack('<5I',*map(len,blobs))+b''.join(blobs)
def unpack(d,model=None):
    assert d[:4]==b'E217'
    i,j=d[4:6]
    m,pm,h=model or models(i,j)
    assert h==d[6:14]
    out=[]
    pos=106
    for n in struct.unpack_from('<5I',d,86):
        blob=d[pos:pos+n]
        if out:
            idx,p=ctx(m,pm,out[-1])
            a=(np.array(RansDecoder().decode_with_indexes(blob,idx,*TBL))-128).astype('i1').reshape(16,60,104)
        else:
            p=0
            a=unstatic(blob)
        if not out or j!=1: a=np.cumsum(a,axis=-1,dtype='i1')
        out.append(a+p)
        pos+=n
    assert pos==len(d)
    q=np.stack(out,1)
    return q,q*step_for(np.frombuffer(d[22:86],'<f4').reshape(16,1,1,1),struct.unpack_from('<d',d,14)[0])
def run(test):
    old=list(csv.DictReader(open(ROOT/'e15/pairs.csv')))
    assert len(old)==len(rows)==90
    if not test:
        f=open(D17/'results.csv','w')
        w=csv.writer(f)
        w.writerow('sample,group,budget,B,J0,J1,J2,J3'.split(','))
    for r in old[:1] if test else old:
        p=src(r)
        q,x=decode(p)
        i=names.index(groups[r['sample']])
        sizes=[]
        for j in (1,2,3):
            model=models(i,j) if not test else (scale_net().eval(),predictor(i) if j!=3 else None,b'12345678')
            d=encode(q,p.read_bytes(),i,j,model)
            if not test:
                dst=D17/(r['sample']+'_'+str(j)+'_'+p.name)
                dst.write_bytes(d)
                d=dst.read_bytes()
            a,b=unpack(d,model if test else None)
            assert np.array_equal(a,q) and np.array_equal(b,x)
            sizes.append(len(d))
        if not test:
            w.writerow([r['sample'],r['group'],r['budget'],r['previous'],r['rate_bytes'],*sizes])
            f.flush()
    if not test: f.close()
    print('roundtrip ok',test)
if __name__=='__main__':
    if sys.argv[1]=='train': train()
    else: run(sys.argv[1]=='test')
