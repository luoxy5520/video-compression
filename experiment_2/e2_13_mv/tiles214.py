from code_prob import *
OUT=ROOT/'tiles214'
OUT.mkdir(exist_ok=True)
def expand_ids(ids):
    return np.broadcast_to(ids.reshape(4,15,26).repeat(4,1).repeat(4,2),(16,4,60,104)).ravel().tolist()
def encode(q,data):
    first=static(transform(q,'space_x')[:,0])
    fs=[]; sides=[]; vals=[]; scores=[]
    for mode in ['channel_i8','space_x','delta_all','delta_x']:
        a=transform(q,mode)[:,1:].view('u1')
        f=quant((np.bincount(a.ravel(),minlength=256)/a.size)[None])[0]
        cost=-np.log2(f[a]/65536)
        scores.append(cost.reshape(16,4,15,4,26,4).sum((0,3,5)))
        fs.append(f)
        side=zstd(f.astype('<u2').tobytes())
        sides.append(struct.pack('<I',len(side))+side)
        vals.append(a.ravel())
    modes=np.argmin(scores,axis=0).astype('u1').ravel()
    bits=np.bitwise_or.reduce(modes.reshape(-1,4)<<np.array([0,2,4,6],'u1'),axis=1)
    ids=expand_ids(modes)
    v=np.choose(ids,vals)
    chunk=RansEncoder().encode_with_indexes(v.tolist(),ids,*tables(np.stack(fs)))
    return b'E214'+data[6:78]+struct.pack('<I',len(first))+first+b''.join(sides)+bits.tobytes()+chunk
def unpack(d):
    assert d[:4]==b'E214'
    pos=80+struct.unpack_from('<I',d,76)[0]
    q=np.empty((16,5,60,104),'i1')
    q[:,0]=np.cumsum(unstatic(d[80:pos]),-1,dtype='i1')
    fs=[]
    for j in range(4):
        n=struct.unpack_from('<I',d,pos)[0]
        fs.append(np.frombuffer(zstd(d[pos+4:pos+4+n],512),'<u2'))
        pos+=4+n
    ids=expand_ids(((np.frombuffer(d[pos:pos+390],'u1')[:,None]>>np.array([0,2,4,6]))&3).ravel())
    z=np.array(RansDecoder().decode_with_indexes(d[pos+390:],ids,*tables(np.stack(fs))),dtype='u1').view('i1').reshape(16,4,60,104)
    grid=np.asarray(ids).reshape(z.shape)[0]
    for t in range(4):
        for c in range(104):
            k=grid[t,:,c]
            pred=q[:,t,:,c]*(k>=2)
            if c: pred+=(q[:,t+1,:,c-1]-q[:,t,:,c-1]*(k>=2))*(k%2==1)
            q[:,t+1,:,c]=pred+z[:,t,:,c]
    return q,q*step_for(np.frombuffer(d[12:76],'<f4').reshape(16,1,1,1),struct.unpack_from('<d',d,4)[0])
import sys
w=csv.writer(sys.stdout)
w.writerow(['sample','budget','B','tile'])
for r in csv.DictReader(open(ROOT/'e17/results.csv')):
    p=src(r)
    q,x=decode(p)
    dst=OUT/(r['sample']+'_'+p.name)
    dst.write_bytes(encode(q,p.read_bytes()))
    a,b=unpack(dst.read_bytes())
    assert np.array_equal(q,a) and np.array_equal(x,b)
    w.writerow([r['sample'],r['budget'],r['B'],dst.stat().st_size])
