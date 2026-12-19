"""E21C: mode 0 intra, 1 temporal, 2..25 offsets, 26 exact skip.
Skip is a zero residual in the dense rANS tensor (no symbol omission).
"""
from test_mv import (ROOT, OFF, C,T,H,W,B, search, np, zlib, struct, csv,
                     tempfile, Path, compress, transform, MODES, decode, step_for)

def blocks(x):
    return x.reshape(C,T-1,H//B,B,W//B,B).sum((0,3,5))

def predict(ref, m):
    ids = m.repeat(B,0).repeat(B,1)
    dy,dx = np.asarray(OFF)[np.where((ids==26)|(ids==0),0,ids.astype(int)-1)].transpose(2,0,1)
    y = np.clip(np.arange(H)[:,None]+dy,0,H-1)
    x = np.clip(np.arange(W)+dx,0,W-1)
    return ref[:,y,x]*(ids!=0)

def apply(q,m,inv=False):
    out=q.copy()
    for t,idx in enumerate(m,1):
        pred=predict((out if inv else q)[:,t-1],idx)
        out[:,t]=q[:,t]+pred if inv else q[:,t]-pred
    return out

def select(q,mv):
    # Approximate per-channel code lengths from an equal mixture of candidates.
    candidates=[np.zeros_like(mv),np.ones_like(mv),mv+1]
    residuals=[apply(q,m)[:,1:] for m in candidates]
    hist=np.stack([np.bincount(np.stack(residuals,axis=1)[i].view('u1').ravel(),
                               minlength=256) for i in range(C)])
    cost=-np.log2((hist+1)/(hist.sum(1,keepdims=True)+256))
    scores=[blocks(cost[np.arange(C)[:,None,None,None],r.view('u1')]) for r in residuals]
    skip=blocks(residuals[1]!=0)==0
    no=np.where(skip,26,np.where(scores[1]<=scores[0],1,0)).astype('u1')
    yes=np.where((~skip)&(scores[2]+5<np.minimum(*scores[:2])),mv+1,no)
    return no,yes

def write(path,data,q,m):
    side=zlib.compress(m.tobytes(),9)
    res=apply(q,m)
    # Identical horizontal transform and entropy coder for every arm.
    payload,_=compress(transform(res,'space_x'))
    inner=b'E210'+bytes([MODES.index('space_x'),1])+data[6:78]+payload
    path.write_bytes(struct.pack('<4sI',b'E21C',len(side))+side+inner)
    return len(inner),len(side)+8

def read(path):
    data=path.read_bytes()
    magic,n=struct.unpack_from('<4sI',data)
    assert magic==b'E21C'
    m=np.frombuffer(zlib.decompress(data[8:8+n]),'u1').reshape(T-1,H//B,W//B)
    assert m.max()<=26
    inner=data[8+n:]
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'inner'
        p.write_bytes(inner)
        res,_=decode(p)
    assert not np.any(blocks(res[:,1:]!=0)[m==26])
    q=apply(res,m,True)
    peak=np.frombuffer(inner[14:78],'<f4').reshape(C,1,1,1)
    return q,q*step_for(peak,struct.unpack_from('<d',inner,6)[0])

def run(row):
    key=Path(row['sample'])/(row['budget']+'.bin')
    src=ROOT.parent/'e2_11_rans'/'results'/key
    q,x=decode(src)
    assert src.stat().st_size==int(row['base'])
    mv=search(q)
    no,yes=select(q,mv)
    for name,m in [('zero',np.ones_like(mv)),('motion',mv+1),('local',no),('local_mv',yes)]:
        p=ROOT/'block_streams'/name/key
        p.parent.mkdir(parents=True,exist_ok=True)
        inner,side=write(p,src.read_bytes(),q,m)
        a,b=read(p)
        assert np.array_equal(q,a) and np.array_equal(x,b)
        yield [row['sample'],row['budget'],row['base'],min(int(row['base']),int(row['total'])),
               name,inner,side,p.stat().st_size,(m==0).sum(),(m==1).sum(),
               ((m>1)&(m<26)).sum(),(m==26).sum()]

if __name__=='__main__':
    with (ROOT/'blocks.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('sample,budget,base,previous,arm,inner,side,total,intra,temporal,moved,skip'.split(','))
        for row in csv.DictReader((ROOT/'mv.csv').open()):
            w.writerows(run(row))
            f.flush()
