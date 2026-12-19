"""Run from e2_13_mv using python oracle215.py dev on an idle GPU."""
from rd214 import *
def cases(x,z,seed):
    e=z-x
    for i in range(16):
        a=z.copy();a[i]=x[i]
        yield 'channel'+str(i),a
    for i in range(5):
        a=z.copy();a[:,i]=x[:,i]
        yield 'time'+str(i),a
    for s in (.25,.5,.75,-1):
        yield 'error_scale'+str(s),x+s*e
    yield 'zero_restored',np.where(z==0,x,z)
    yield 'dc_restored',z-e.mean((2,3),keepdims=True)
    f=np.fft.fft2(e)
    r=np.hypot(np.fft.fftfreq(60)[:,None],np.fft.fftfreq(104))
    for k,mask in [('low',r<=.15),('middle',(r>.15)&(r<.4)),('high',r>=.4)]:
        yield k+'_restored',z-np.fft.ifft2(f*mask).real
    rng=np.random.default_rng(seed)
    yield 'shuffled',x+rng.permuted(e.reshape(16,5,-1),axis=2).reshape(e.shape)
    yield 'sign_flip',x+e*rng.choice([-1,1],size=e.shape)
if __name__=='__main__':
    assert not test
    torch.set_num_threads(2)
    ev=measure.base.b.QualityEvaluator(measure.WanVAE(vae_pth=measure.base.CHECKPOINT+'/Wan2.1_VAE.pth',device='cuda:0'))
    dst=ROOT/'oracle215'
    dst.mkdir(exist_ok=True)
    for item in items:
        x=load(item)
        d=location(item)
        ref=np.load(d/'ref.npy')
        for b in (35000,80000):
            z=np.load(d/f'{b}V.npy')
            path=dst/(item['sample']+'_'+str(b)+'.json')
            results=json.loads(path.read_text()) if path.exists() else {}
            for k,a in [('base',z),*cases(x,z,int(item['sample'][-4:])+21500)]:
                if k in results:continue
                img=ev.decode(torch.from_numpy(a.astype('f')))
                results[k]=dict(ev.compare(ref,img),latent_mse=float(np.mean((x-a)**2)),rgb_mse=float(np.mean((ref.astype('f')-img)**2)))
                save(path,results)
