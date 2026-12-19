from rd214 import *
from PIL import Image
D=ROOT/'p015'
D.mkdir(exist_ok=True)
def probes(x,seed):
    rng=np.random.default_rng(seed)
    a=rng.normal(size=x.shape)
    for i in range(16):
        u=np.zeros_like(a);u[i]=a[i]
        yield 'c'+str(i),u
    for i in range(5):
        u=np.zeros_like(a);u[:,i]=a[:,i]
        yield 't'+str(i),u
    f=np.fft.rfft2(a)
    r=np.hypot(np.fft.fftfreq(60)[:,None],np.fft.rfftfreq(104))
    for key,mask in [('low',r<=.15),('high',r>=.4)]:
        yield key,np.fft.irfft2(f*mask)
def main():
    torch.set_num_threads(2)
    vae=measure.WanVAE(vae_pth=measure.base.CHECKPOINT+'/Wan2.1_VAE.pth',device='cuda:0')
    @torch.no_grad()
    @torch.amp.autocast('cuda',dtype=torch.bfloat16)
    def rgb(a):
        return (vae.decode([torch.from_numpy(a).cuda()])[0].clamp(-1,1).permute(1,2,3,0)+1)*127.5
    for item in items[int(sys.argv[2])::2]:
        name=item['sample']
        d=ROOT/'dev214'/name
        x=load(item)
        ref=rgb(x)
        res={}
        for k,u in probes(x,21500+int(name[-4:])):
            noise=(u*(.01/np.sqrt(np.mean(u*u)))).astype('f')
            res[k]=(rgb(x+noise)-ref).float().square().mean((1,2,3)).tolist()
        save(D/(name+'.json'),res)
        if name in ['sample_0000','sample_1024','sample_1028','sample_0020','sample_1032','sample_1004']:
            raw=subprocess.run('ffmpeg -v error -i'.split()+[str(d/'35000H.264'),'-vf','scale=in_range=limited:out_range=full:in_color_matrix=bt709','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True).stdout
            v=rgb(np.load(d/'35000V.npy')).round().byte().cpu().numpy()
            a=np.load(d/'ref.npy')
            h=np.frombuffer(raw,'u1').reshape(a.shape)
            for t in (0,8,16):
                Image.fromarray(np.concatenate([z[t] for z in [a,v,h]],1)).save(D/f'{name}_{t}.png')
        print(name,flush=True)
main()
