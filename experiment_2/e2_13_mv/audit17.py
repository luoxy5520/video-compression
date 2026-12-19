"""CPU audit. Reuse J2 indices but measure the cost of empirical tables."""
from joint import *

def actual(idx, v, n):
    cnt=np.bincount(idx*256+v,minlength=n*256).reshape(n,256)
    freq=quant(cnt/np.maximum(1,cnt.sum(1,keepdims=True)))
    side=zstd(freq.astype('<u2').tobytes())
    raw=struct.pack('<I',len(side))+side
    tab=tables(freq)
    chunks=[]
    for part,ids in zip(np.split(v,4),np.split(idx,4)):
        labels=ids.tolist()
        chunks.append(RansEncoder().encode_with_indexes(part.tolist(),labels,*tab))
    raw+=b''.join(chunks)
    end=4+struct.unpack_from('<I',raw)[0]
    table=tables(np.frombuffer(zstd(raw[4:end],n*512),'<u2').reshape(n,256))
    for part,ids,c in zip(np.split(v,4),np.split(idx,4),chunks):
        assert np.array_equal(part,RansDecoder().decode_with_indexes(raw[end:end+len(c)],ids.tolist(),*table))
        end+=len(c)
    assert end==len(raw)
    return len(raw),4+len(side)
w=csv.writer(sys.stdout)
w.writerow('sample,budget,common,J2,channel,cside,scale,sside,one,oside'.split(','))
for r in csv.DictReader(open(D17/'results.csv')):
    data=(D17/(r['sample']+'_2_'+r['budget']+'.bin')).read_bytes()
    assert len(data)==int(r['J2'])
    m,pm,h=models(data[4],2)
    assert data[5]==2 and h==data[6:14]
    q,x=decode(src(r))
    pos=106+struct.unpack_from('<I',data,86)[0]
    common=pos
    ids=[]; vals=[]
    for t,l in enumerate(struct.unpack_from('<4I',data,90),1):
        idx,p=ctx(m,pm,q[:,t-1])
        v=np.asarray(RansDecoder().decode_with_indexes(data[pos:pos+l],idx,*TBL))
        z=(v-128).astype('i1').reshape(16,60,104)
        assert np.array_equal(z.cumsum(-1,dtype='i1')+p,q[:,t])
        pos+=l
        ids.extend(idx); vals.append(v)
    assert pos==len(data)
    v=np.concatenate(vals)
    out=[r['sample'],r['budget'],common,len(data)]
    for i,n in [(np.tile(labels,4),16),(np.asarray(ids),21),(np.zeros_like(v),1)]:
        length,side=actual(i,v,n)
        out.extend([common+length,side])
    w.writerow(out)
