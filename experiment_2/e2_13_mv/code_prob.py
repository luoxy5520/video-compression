from prob import *
from entropy import zstd
from compressai.ans import RansEncoder,RansDecoder
N=16*60*104
labels=np.repeat(np.arange(16),N//16).tolist()
def tables(freq):
    cdf=np.column_stack((np.zeros(len(freq),int),freq.astype('i8').cumsum(1),np.full(len(freq),65536))).tolist()
    return cdf,[258]*len(freq),[0]*len(freq)
def quant(p):
    f=(p*65279).astype('i8')+1
    f[np.arange(len(f)),p.argmax(1)]+=65535-f.sum(1)
    return f
def static(q):
    v=q.ravel().view('u1')
    counts=np.stack([np.bincount(c,minlength=256) for c in v.reshape(16,-1)])
    freq=quant(counts/(N//16))
    side=zstd(freq.astype('<u2').tobytes())
    return struct.pack('<I',len(side))+side+RansEncoder().encode_with_indexes(v.tolist(),labels,*tables(freq))
def unstatic(blob):
    n=struct.unpack_from('<I',blob)[0]
    f=np.frombuffer(zstd(blob[4:4+n],8192),'<u2').reshape(16,256)
    return np.array(RansDecoder().decode_with_indexes(blob[4+n:],labels,*tables(f)),dtype='u1').view('i1').reshape(16,60,104)
def load(i):
    path=P/f'{i}.pt'
    m=network()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.eval(),hashlib.sha256(path.read_bytes()).digest()[:8]
@torch.no_grad()
def context(m,prev):
    x=torch.tensor(prev,dtype=torch.float32)[None]
    mu,s=params(m,x,x.square().mean().sqrt().clamp_min(.25))
    ids=((mu.round()+127)*21+(s.log2()*2).round()+8).int().numpy().ravel()
    u,idx=np.unique(ids,return_inverse=True)
    center=u//21-127
    scale=2.**((u%21-8)*.5)
    edges=(np.arange(-127.5,127.5)[None,:]-center[:,None])/scale[:,None]
    cdf=1/(1+np.exp(np.clip(-edges,-60,60)))
    p=np.diff(cdf,axis=1,prepend=0.,append=1.)
    return idx.ravel().tolist(),*tables(quant(p))
def unpack(path):
    data=path.read_bytes()
    assert data[:4]==b'E216'
    m,h=load(data[4])
    assert h==data[5:13]
    ratio=struct.unpack_from('<d',data,13)[0]
    peak=np.frombuffer(data[21:85],'<f4').reshape(16,1,1,1)
    pos=105
    out=[]
    for n in struct.unpack_from('<5I',data,85):
        blob=data[pos:pos+n]
        if not out:
            a=unstatic(blob)
            a=np.cumsum(a,axis=-1,dtype='i1')
        else:
            vals=RansDecoder().decode_with_indexes(blob,*context(m,out[-1]))
            a=(np.array(vals)-128).astype('i1').reshape(16,60,104)
        out.append(a)
        pos+=n
    assert pos==len(data)
    q=np.stack(out,1)
    return q,q*step_for(peak,ratio)
def run(r):
    p=src(r)
    q,x=decode(p)
    i=names.index(groups[r['sample']])
    m,h=load(i)
    t0=time.perf_counter()
    blobs=[static(transform(q,'space_x')[:,0])]
    for t in range(1,5):
        v=(q[:,t].astype('i2')+128).ravel().tolist()
        blobs.append(RansEncoder().encode_with_indexes(v,*context(m,q[:,t-1])))
    dst=P/(r['sample']+'_'+p.name)
    dst.write_bytes(b'E216'+bytes([i])+h+p.read_bytes()[6:78]+struct.pack('<5I',*map(len,blobs))+b''.join(blobs))
    t1=time.perf_counter()
    a,b=unpack(dst)
    t2=time.perf_counter()
    assert np.array_equal(q,a) and np.array_equal(x,b)
    plain=92+len(blobs[0])
    for t in range(1,5):
        z=static(q[:,t])
        assert np.array_equal(unstatic(z),q[:,t])
        plain+=len(z)
    return [r['sample'],groups[r['sample']],r['budget'],r['previous'],r['rate_bytes'],plain,len(blobs[0]),dst.stat().st_size,t1-t0,t2-t1]
if __name__=='__main__':
    with open(P/'results.csv','w') as f:
        w=csv.writer(f)
        w.writerow('sample,group,budget,previous,rate,static,first,size,enc,dec'.split(','))
        for r in csv.DictReader(open(ROOT/'e15/pairs.csv')):
            w.writerow(run(r))
            f.flush()
