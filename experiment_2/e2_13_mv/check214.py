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
def screen(q,common):
    mats=[]
    side=0
    for mode in ['channel_i8','space_x','delta_all','delta_x']:
        a=transform(q,mode)[:,1:].view('u1')
        freq=quant((np.bincount(a.ravel(),minlength=256)/a.size)[None])[0]
        side+=4+len(zstd(freq.astype('<u2').tobytes()))
        mats.append(-np.log2(freq[a]/65536))
    cost=np.stack(mats)
    out=[side]
    for c in [cost.sum((1,3,4)),cost.sum((2,3,4)),cost.reshape(4,16,4,15,4,26,4).sum((1,4,6))]:
        val=c.min(0)
        out.append(common+side+(val.sum()+2*val.size)/8)
    return out
fields='sample budget B header tables slice channel block'.split()
for j in (2,3):
    fields+=['j%d_'%j+k for k in 'zero entropy one scale expected actual mid half'.split()]
w=csv.writer(sys.stdout)
w.writerow(fields)
for r in csv.DictReader(open(D17/'results.csv')):
    q,_=decode(src(r))
    row=[r['sample'],r['budget'],r['B']]
    for j in (2,3):
        data=(D17/(r['sample']+'_'+str(j)+'_'+r['budget']+'.bin')).read_bytes()
        m,pm,h=models(data[4],j)
        assert data[5]==j and h==data[6:14] and len(data)==int(r['J'+str(j)])
        pos=106+struct.unpack_from('<I',data,86)[0]
        if j==2:
            common=pos
            row.extend([common,*screen(q,common)])
        assert pos==common
        ids=[]; vals=[]; halves=[]
        for t,l in enumerate(struct.unpack_from('<4I',data,90),1):
            idx,p=ctx(m,pm,q[:,t-1])
            v=np.asarray(RansDecoder().decode_with_indexes(data[pos:pos+l],idx,*TBL))
            z=(v-128).astype('i1').reshape(16,60,104)
            assert np.array_equal(z.cumsum(-1,dtype='i1')+p,q[:,t])
            if j==2:
                a=q[:,t]-np.rint(p*.5).astype('i1')
                a[...,1:]=a[...,1:]-a[...,:-1]
                halves.append(a.astype(int).ravel()+128)
            pos+=l
            ids.extend(idx); vals.append(v)
        assert pos==len(data)
        v=np.concatenate(vals); ids=np.array(ids)
        hist=np.bincount(v,minlength=256)/len(v)
        ent=-np.sum(hist[hist>0]*np.log2(hist[hist>0]))
        one=actual(np.zeros_like(v),v,1)[0]+common
        scale=actual(ids,v,21)[0]+common
        prob=np.diff(np.array(TBL[0]),axis=1)[ids,v]/65536
        mid=-(np.log2((prob+hist[v])/2)).sum()/8
        half=actual(np.zeros_like(v),np.concatenate(halves),1)[0]+common if halves else 0
        row.extend([(v==128).mean(),ent,one,scale,-np.log2(prob).sum()/8,len(data)-common,mid,half])
    w.writerow(row)
