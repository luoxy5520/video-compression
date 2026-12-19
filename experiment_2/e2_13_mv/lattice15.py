from rd214 import *
from v214 import unpack
import test_mv
torch.set_num_threads(1)
w=csv.writer(sys.stdout)
w.writerow('sample budget changed ties outside_ties implicit_zero_fraction'.split())
for item in items:
    x=load(item)
    for b in [35000,80000]:
        p=ROOT/'dev214'/item['sample']/f'{b}V.bin'
        data=p.read_bytes()
        if data[:4]==b'E21V':q,z=unpack(data)
        elif data[:4]==b'E210':q,z=decode(p)
        else:q,z=test_mv.unpack(p)
        ratio=json.loads(p.with_suffix('.json').read_text())['ratio']
        peak=np.abs(x).max(axis=(1,2,3),keepdims=True).astype('<f4')
        s=step_for(peak,ratio)
        y=(x/s).astype('f8')
        assert np.array_equal(np.rint(y),q)
        reconstructed=np.zeros_like(y)
        for t in range(5):
            pred=reconstructed[:,t-1] if t else 0
            reconstructed[:,t]=pred+np.rint(y[:,t]-pred)
        tie=np.abs(y-np.rint(y))==.5
        dif=q!=reconstructed
        w.writerow([item['sample'],b,dif.sum(),tie.sum(),(dif&~tie).sum(),(np.diff(reconstructed,axis=1)==0).mean()])
