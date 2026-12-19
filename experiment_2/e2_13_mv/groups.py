"""E21D: mode 0 intra, 1 temporal, 2..25 offsets, 26 exact skip.
Skip is a zero residual in the dense rANS tensor (no symbol omission).
"""
from test_mv import (ROOT, OFF, C,T,H,W,B, search, np, zlib, struct, csv,
                     tempfile, Path, compress, transform, MODES, decode, step_for)

def blocks(x):
    return x.reshape(len(x),T-1,H//B,B,W//B,B).sum((0,3,5))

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
    combined=np.stack(residuals,axis=1)
    hist=np.stack([np.bincount(combined[i].view('u1').ravel(),
                               minlength=256) for i in range(len(q))])
    cost=-np.log2((hist+1)/(hist.sum(1,keepdims=True)+256))
    scores=[blocks(cost[np.arange(len(q))[:,None,None,None],r.view('u1')]) for r in residuals]
    skip=blocks(residuals[1]!=0)==0
    no=np.where(skip,26,np.where(scores[1]<=scores[0],1,0)).astype('u1')
    yes=np.where((~skip)&(scores[2]+5<np.minimum(*scores[:2])),mv+1,no)
    return no,yes

def write(path,data,q,m):
    side=zlib.compress(m.tobytes(),9)
    res=np.concatenate([apply(a,b) for a,b in zip(np.split(q,len(m)),m)])
    # Identical horizontal transform and entropy coder for every arm.
    payload,_=compress(transform(res,'space_x'))
    inner=b'E210'+bytes([MODES.index('space_x'),1])+data[6:78]+payload
    path.write_bytes(struct.pack('<4sBI',b'E21D',len(m),len(side))+side+inner)
    return len(inner),len(side)+9

def read(path):
    data=path.read_bytes()
    magic,g,n=struct.unpack_from('<4sBI',data)
    assert magic==b'E21D' and g in (1,2,4,16)
    m=np.frombuffer(zlib.decompress(data[9:9+n]),'u1').reshape(g,T-1,H//B,W//B)
    assert m.max()<=26
    inner=data[9+n:]
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'inner'
        p.write_bytes(inner)
        res,_=decode(p)
    parts=np.split(res,g)
    for a,b in zip(parts,m):
        assert not np.any(blocks(a[:,1:]!=0)[b==26])
    q=np.concatenate([apply(a,b,True) for a,b in zip(parts,m)])
    peak=np.frombuffer(inner[14:78],'<f4').reshape(C,1,1,1)
    return q,q*step_for(peak,struct.unpack_from('<d',inner,6)[0])


def run(row):
    key=Path(row['sample'])/(row['budget']+'.bin')
    src=ROOT.parent/'e2_11_rans'/'results'/key
    q,x=decode(src)
    data=src.read_bytes()
    assert len(data)==int(row['base'])
    ref=np.pad(q[:,:-1].astype('i2'),((0,0),(0,0),(2,2),(2,2)),mode='edge')
    costs=[]
    for dy,dx in OFF:
        err=np.abs(q[:,1:]-ref[:,:,2+dy:2+dy+H,2+dx:2+dx+W])
        costs.append(err.reshape(C,T-1,H//B,B,W//B,B).sum((3,5),dtype='i4'))
    costs=np.stack(costs)
    out=[]
    options={'previous':ROOT/'selected'/key}
    assert options['previous'].stat().st_size==int(row['previous'])
    for width in (16,8,4,1):
        g=C//width
        mv=costs.reshape(len(OFF),g,width,T-1,H//B,W//B).sum(2).argmin(0).astype('u1')
        m=np.stack([select(a,b)[1] for a,b in zip(np.split(q,g),mv)])
        p=ROOT/'group_streams'/str(width)/key
        p.parent.mkdir(exist_ok=True,parents=True)
        inner,side=write(p,data,q,m)
        a,b=read(p)
        assert np.array_equal(q,a) and np.array_equal(x,b)
        if width==16:
            assert inner==int(row['inner']) and side==int(row['side'])+1
        options[str(width)]=p
        out.append([row['sample'],row['budget'],len(data),row['previous'],width,inner,side,p.stat().st_size])
    best=min(options,key=lambda k:options[k].stat().st_size)
    dst=ROOT/'group_streams'/'best'/key
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_bytes(options[best].read_bytes())
    from test_mv import unpack
    reader={b'E210':decode,b'E213':unpack,b'E21D':read}[dst.read_bytes()[:4]]
    a,b=reader(dst)
    assert np.array_equal(q,a) and np.array_equal(x,b)
    return [r+[best,dst.stat().st_size] for r in out]

if __name__=='__main__':
    from multiprocessing import get_context
    rows=[r for r in csv.DictReader((ROOT/'blocks.csv').open()) if r['arm']=='local_mv']
    assert len(rows)==90
    with (ROOT/'groups.csv').open('w') as f,get_context('spawn').Pool(3) as pool:
        w=csv.writer(f)
        w.writerow('sample,budget,base,previous,width,inner,side,total,best,size'.split(','))
        for result in pool.imap(run,rows):
            w.writerows(result)
            f.flush()
