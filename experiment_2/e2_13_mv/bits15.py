from v214 import *
import json
result={}
for d in sorted((ROOT/'dev214').glob('sample*')):
    b=(d/'35000V.bin').read_bytes()
    assert b[:4]==b'E21V'
    q,z=unpack(b)
    assert np.array_equal(z,np.load(d/'35000V.npy'))
    n,use,typ,l=struct.unpack_from('<IBBH',b,76)
    h=struct.unpack_from('<I',b,84)[0]
    f=np.frombuffer(zstd(b[88:88+h],8192),'<u2').reshape(16,256)
    first=transform(q,'space_x')[:,0].view('u1')
    a=-np.log2(f[np.arange(16)[:,None,None],first].astype(float)/65536)
    buf=b[84+n:84+n+l]
    if typ==0:m=(np.unpackbits(np.frombuffer(buf,'u1')).reshape(-1,3)*[1,2,4]).sum(1).reshape(4,30,52)
    else:
        m=np.frombuffer(zlib.decompress(buf),'u1').reshape(4,30,52)
        if typ==2:m=m.cumsum(-1,dtype='u1')
    idx=m.repeat(2,1).repeat(2,2)
    start=84+n+l
    sz=struct.unpack_from('<I',b,start)[0]
    f=np.frombuffer(zstd(b[start+4:start+4+sz],(6+6*use)*512),'<u2').reshape(-1,256)
    v=np.choose(idx[None],matrices(q))
    cost=-np.log2(f[idx+6*use*context(q),v].astype(float)/65536)
    slices=[a.sum()/8]+(cost.sum((0,2,3))/8).tolist()
    channels=((a.sum((1,2))+cost.sum((1,2,3)))/8).tolist()
    modes=[cost[:,idx==i].sum()/8 for i in range(6)]
    assert abs(sum(slices)+84+h+4+l+4+sz-len(b))<24
    result[d.name]=dict(size=len(b),header=84,tables=h+sz+8,map=l,first=n-4-h,others=len(b)-start-4-sz,slices=slices,channels=channels,modes=modes,counts=np.bincount(m.ravel(),minlength=6).tolist())
print(json.dumps(result))
