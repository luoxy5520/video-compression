from tilebase import *
import zlib,sys
def matrices(q):
    a=[transform(q,k)[:,1:] for k in ['channel_i8','space_x','delta_all','delta_x']]
    r=q[:,1:]-np.rint(q[:,:-1]*.5).astype('i1')
    a.extend([r,transform(r,'space_x')])
    return np.stack(a).view('u1')
def freq(v):
    count=np.bincount(v.ravel(),minlength=256)
    return quant((count/max(1,count.sum()))[None])[0]
def choose(a,fs,k):
    n,t,h,w=a.shape[1:]
    scores=[]
    for v,f in zip(a,fs):
        z=-np.log2(f[v]/65536)
        scores.append(np.add.reduceat(np.add.reduceat(z.sum(0),np.arange(0,h,k),axis=1),np.arange(0,w,k),axis=2))
    m=np.argmin(scores,axis=0).astype('u1')
    idx=m.repeat(k,1).repeat(k,2)[:,:h,:w]
    v=np.choose(idx[None],a)
    return m,idx,v
def maps(m,n):
    width=2 if n==4 else 3
    raw=np.packbits(((m.ravel()[:,None]>>np.arange(width))&1).astype('u1')).tobytes()
    return [raw,zlib.compress(m.tobytes(),6),zlib.compress(np.diff(m,axis=-1,prepend=np.zeros_like(m[:,:,:1])).tobytes(),6)]
def costs(v,idx,n):
    num=idx.astype('i4')*256+v
    cnt=np.bincount(num.ravel(),minlength=256*n).reshape(n,256)
    fs=quant(cnt/np.maximum(1,cnt.sum(1,keepdims=True)))
    return fs,4+len(zstd(fs.astype('<u2').tobytes()))+float((-np.log2(fs/65536)*cnt).sum())/8
def context(q):
    x=np.abs(q[:,1:].astype(int))
    c=np.zeros_like(x)
    c[:,:,:,1:]+=x[:,:,:,:-1]
    c[:,:,1:]+=x[:,:,:-1]
    return (c!=0).astype('i4')
def run(r):
    q,_=decode(src(r))
    a=matrices(q)
    first=86+len(static(transform(q,'space_x')[:,0]))+6
    init=[freq(v) for v in a]
    res=[r['sample'],r['budget'],r['B'],(ROOT/'tiles214'/(r['sample']+'_'+r['budget']+'.bin')).stat().st_size]
    for k,n in [(4,4),(2,4),(8,4),(4,6)]:
        fs=init[:n]
        for step in range(3):
            m,idx,v=choose(a[:n],fs,k)
            fs,body=costs(v,idx,n)
            sizes=list(map(len,maps(m,n)))
            res.append(round(first+min(sizes)+body,2))
            if step==0 and k==4 and n==4:
                res.append(sizes[0]-min(sizes))
                res.append(round(first+min(sizes)+costs(v,idx+n*context(q),n*2)[1],2))
    return res
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    w=csv.writer(sys.stdout)
    w.writerow('sample budget B T k40 mapSaved ctx k41 k42 k20 k21 k22 k80 k81 k82 half0 half1 half2'.split())
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(run,csv.DictReader(open(ROOT/'e17/results.csv'))):w.writerow(row)
