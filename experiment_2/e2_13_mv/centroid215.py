import csv,json,torch,sys,numpy as np
from pathlib import Path
torch.set_num_threads(1)
D=Path.cwd()
groups=dict(list(csv.reader(open('folds.csv')))[1:])
w=csv.writer(sys.stdout)
w.writerow('sample budget baseline gain_global gain_centroid gain_zero gain_ch centroid1'.split())
pool={}
for i in json.loads((D.parent/'e2_11_rans/inputs.json').read_text()):
    name=i['sample']
    x=torch.load(i['path'],weights_only=True,map_location='cpu').double().reshape(16,5,60,104).numpy()
    pool[name]=x
for b in (35000,80000):
    data={}
    for name,x in pool.items():
        z=np.load(D/'dev214'/name/f'{b}V.npy').astype(float)
        step=np.where(z==0,np.inf,abs(z)).min((1,2,3),keepdims=True)
        assert np.isfinite(step).all()
        q=np.rint(z/step)
        assert np.allclose(q*step,z)
        ix=np.minimum(abs(q),7).astype(int)
        count=np.bincount(ix.ravel(),weights=np.broadcast_to(step**2,q.shape).ravel(),minlength=8)
        err=np.bincount(ix.ravel(),weights=((x-z)*np.sign(q)*step).ravel(),minlength=8)
        data[name]=z,step,ix,count,err
    for name,x in pool.items():
        z,step,ix,_,_=data[name]
        train=[k for k in pool if groups[k]!=groups[name]]
        coef=sum((pool[k]*data[k][0]).sum() for k in train)/sum((data[k][0]**2).sum() for k in train)
        off=sum(data[k][4] for k in train)/np.maximum(sum(data[k][3] for k in train),1e-12)
        rec=z+np.sign(z)*step*off[ix]
        mse=np.mean((x-z)**2)
        w.writerow([name,b,mse,1-np.mean((x-coef*z)**2)/mse,1-np.mean((x-rec)**2)/mse,1-np.mean((x-np.where(ix==0,x,z))**2)/mse,1-np.mean((x-(z+(x-z).mean((2,3),keepdims=True)))**2)/mse,1+off[1]])
