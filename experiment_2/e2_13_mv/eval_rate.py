from learn import *
torch.backends.mkldnn.enabled=False
@torch.no_grad()
def pred(m,q):
    x=torch.tensor(q,dtype=torch.float32)[None]
    s=x.square().mean().sqrt().clamp_min(.5)
    return (x+m(x/s)*s).round().clamp(-127,127)[0].numpy().astype('i1')
def model(i):
    path=D/f'{i}.pt'
    m=net()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.eval(),hashlib.sha256(path.read_bytes()).digest()[:8]
def unpack(p):
    data=p.read_bytes()
    assert data[:4]==b'E21L'
    m,h=model(data[4])
    assert h==data[5:13]
    inner=data[13:]
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'r'
        f.write_bytes(inner)
        r,_=decode(f)
    q=r.copy()
    for t in range(1,5):
        q[:,t]+=pred(m,q[:,t-1])
    return q,q*step_for(np.frombuffer(inner[14:78],'<f4').reshape(16,1,1,1),struct.unpack_from('<d',inner,6)[0])
import time
def stats(symbols):
    counts=np.stack([np.bincount(v.view('u1').ravel(),minlength=256) for v in symbols])
    p=counts/counts.sum(1,keepdims=True)
    return -(p*np.log2(p.clip(1e-20))).sum(1).mean(),(symbols==0).mean()
def encode(r,q,x,arm):
    global D
    D=ROOT/'e15'/arm
    p=src(r)
    data=p.read_bytes()
    i=names.index(groups[r['sample']])
    m,h=model(i)
    start=time.perf_counter()
    y=np.stack([pred(m,q[:,t]) for t in range(4)],1)
    res=q.copy()
    res[:,1:]-=y
    sym=transform(res,'space_x')
    payload,side=compress(sym)
    dst=D/(r['sample']+'_'+p.name)
    dst.write_bytes(b'E21L'+bytes([i])+h+b'E210'+bytes([MODES.index('space_x'),1])+data[6:78]+payload)
    enc=time.perf_counter()-start
    a,b=unpack(dst)
    dec=time.perf_counter()-start-enc
    assert np.array_equal(a,q) and np.array_equal(b,x)
    return [dst.stat().st_size,side,np.abs(q[:,1:].astype(float)-y).mean(),*stats(res[:,1:]),*stats(sym),enc,dec]
prior={(r['sample'],r['budget']):r for r in csv.DictReader(open(ROOT/'e1/results.csv'))}
with open(ROOT/'e15/pairs.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['sample','group','budget','previous','zero','e1']+[arm+'_'+k for arm in ('control','rate') for k in 'bytes side mae entropy zeros coded_entropy coded_zeros enc dec'.split()])
    for i,name in enumerate(names):
        for arm in ('rate','control'):
            deadline=time.time()+1800
            while not (ROOT/'e15'/arm/f'{i}.pt').exists():
                assert time.time()<deadline
                time.sleep(3)
        time.sleep(1)
        for r in rows:
            if groups[r['sample']]!=name: continue
            q,x=decode(src(r))
            old=prior[r['sample'],r['budget']]
            assert old['base']==r['base']
            w.writerow([r['sample'],name,r['budget'],old['previous'],old['zero'],old['learned'],*encode(r,q,x,'control'),*encode(r,q,x,'rate')])
            f.flush()
