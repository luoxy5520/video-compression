from screen_v2 import *
Y,X=np.indices((60,104))
diags=[np.where(Y+X==k) for k in range(163)]
order=np.concatenate([y*104+x for y,x in diags])
def pack(q,data,approx=False):
    first=static(transform(q,'space_x')[:,0])
    a=matrices(q)
    fs=[freq(v) for v in a]
    for _ in range(3):
        m,idx,v=choose(a,fs,2)
        fs,body=costs(v,idx,6)
    group=idx+6*context(q)
    gf,gb=costs(v,group,12)
    use=gb<body
    if use:fs,body=gf,gb
    else:group=np.broadcast_to(idx,v.shape)
    typ,mode=min(enumerate(maps(m,6)),key=lambda p:len(p[1]))
    head=b'E21V'+data[6:78]+struct.pack('<IBBH',len(first),use,typ,len(mode))+first+mode
    if approx:return len(head)+body+6
    side=zstd(fs.astype('<u2').tobytes())
    def seq(b):
        return b.transpose(1,0,2,3).reshape(4,16,-1)[:,:,order].transpose(0,2,1).ravel().tolist()
    blob=RansEncoder().encode_with_indexes(seq(v),seq(group),*tables(fs))
    return head+struct.pack('<I',len(side))+side+blob
def unpack(d):
    assert d[:4]==b'E21V'
    n,use,typ,l=struct.unpack_from('<IBBH',d,76)
    q=np.zeros((5,60,104,16),'i1')
    q[0]=np.cumsum(unstatic(d[84:84+n]),axis=2,dtype='i1').transpose(1,2,0)
    buf=d[84+n:84+n+l]
    if typ==0:
        m=(np.unpackbits(np.frombuffer(buf,'u1')).reshape(-1,3)*[1,2,4]).sum(1).reshape(4,30,52)
    else:
        m=np.frombuffer(zlib.decompress(buf),'u1').reshape(4,30,52)
        if typ==2:m=m.cumsum(-1,dtype='u1')
    idx=m.repeat(2,1).repeat(2,2)
    start=84+n+l
    sz=struct.unpack_from('<I',d,start)[0]
    ntable=12 if use else 6
    tab=tables(np.frombuffer(zstd(d[start+4:start+4+sz],ntable*512),'<u2').reshape(ntable,256))
    dec=RansDecoder()
    dec.set_stream(d[start+4+sz:])
    for t in range(1,5):
        for y,x in diags:
            k=idx[t-1,y,x,None]
            left=q[t,y,x-1]*(x[:,None]>0)
            top=q[t,y-1,x]*(y[:,None]>0)
            ids=k+6*use*((left!=0)|(top!=0))
            z=np.array(dec.decode_stream(ids.ravel().tolist(),*tab),'u1').view('i1').reshape(-1,16)
            def pred(a):
                return np.where(k>=4,np.rint(a*.5).astype('i1'),a*(k>=2))
            q[t,y,x]=z+pred(q[t-1,y,x])+(k%2)*(left-pred(q[t-1,y,x-1])*(x[:,None]>0))
    q=q.transpose(3,0,1,2)
    return q,q*step_for(np.frombuffer(d[12:76],'<f4').reshape(16,1,1,1),struct.unpack_from('<d',d,4)[0])
def trial(r):
    q,z=decode(src(r))
    b=pack(q,src(r).read_bytes())
    y,w=unpack(b)
    assert np.array_equal(q,y) and np.array_equal(z,w)
    return [r['sample'],r['budget'],r['B'],len(b),b[80],b[81]]
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    w=csv.writer(sys.stdout)
    w.writerow('sample budget B V ctx map'.split())
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(trial,csv.DictReader(open(ROOT/'e17/results.csv'))):w.writerow(r)
