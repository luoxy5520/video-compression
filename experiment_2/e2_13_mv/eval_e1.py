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
with open(D/'results.csv','w') as f:
    w=csv.writer(f)
    w.writerow('sample,group,budget,base,previous,zero,learned,mae_zero,mae_model,weight'.split(','))
    for r in rows:
        group=groups[r['sample']]
        i=names.index(group)
        m,h=model(i)
        p=src(r)
        q,x=decode(p)
        assert p.stat().st_size==int(r['base'])
        y=np.stack([pred(m,q[:,t]) for t in range(4)],1)
        res=q.copy()
        res[:,1:]-=y
        def pack(a):
            return b'E210'+bytes([MODES.index('space_x'),1])+p.read_bytes()[6:78]+compress(transform(a,'space_x'))[0]
        dst=D/(r['sample']+'_'+p.name)
        dst.write_bytes(b'E21L'+bytes([i])+h+pack(res))
        a,b=unpack(dst)
        assert np.array_equal(q,a) and np.array_equal(x,b)
        z=transform(q,'delta_all')
        mae=lambda v: np.abs(q[:,1:].astype(float)-v).mean()
        w.writerow([r['sample'],group,r['budget'],len(p.read_bytes()),(ROOT/'selected'/r['sample']/p.name).stat().st_size,len(pack(z)),dst.stat().st_size,mae(q[:,:-1]),mae(y),(D/f'{i}.pt').stat().st_size])
        f.flush()
