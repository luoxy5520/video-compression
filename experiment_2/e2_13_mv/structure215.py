import numpy as np,torch,json,csv,sys
from pathlib import Path
D=Path.cwd()
torch.set_num_threads(1)
y,x=np.fft.fftfreq(60)[:,None],np.fft.fftfreq(104)
r=np.hypot(y,x)
def energy(a):return np.mean(a*a)
w=csv.writer(sys.stdout)
w.writerow('sample budget rms low mid high white_high ref_high bias corr cos spatial temporal shrink_gain shrink zero'.split())
for item in json.loads((D.parent/'e2_11_rans/inputs.json').read_text()):
    n=item['sample']
    a=torch.load(item['path'],weights_only=True,map_location='cpu').double().reshape(16,5,60,104).numpy()
    for b in (35000,80000):
        z=np.load(D/'dev214'/n/f'{b}V.npy').astype(float)
        e=z-a
        f=abs(np.fft.fft2(e))**2
        g=abs(np.fft.fft2(a))**2
        lo=f[:,:,r<=.15].sum()/f.sum()
        hi=f[:,:,r>=.4].sum()/f.sum()
        beta=(z*a).mean()/energy(z)
        def cor(u,v):return np.corrcoef(u.ravel(),v.ravel())[0,1]
        w.writerow([n,b,energy(e)**.5,lo,1-lo-hi,hi,(r>=.4).mean(),g[:,:,r>=.4].sum()/g.sum(),energy(e.mean((2,3)))/energy(e),cor(e,a),cor(e,z),cor(e[:,:,:,1:],e[:,:,:,:-1]),cor(e[:,1:],e[:,:-1]),1-energy(beta*z-a)/energy(e),beta,energy(e*(z==0))/energy(e)])
