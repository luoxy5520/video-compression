"""Frozen inference and full-resolution, frame-averaged quality measurements."""
import contextlib
import hashlib
import json
from pathlib import Path
import math
import subprocess
import time
import numpy as np
import torch
from p0_export_trajectory import ROOT, PROJECT, WAN, FlowUniPCMultistepScheduler

def scheduler(n=20):
    s=FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False)
    s.set_timesteps(n,device='cuda',shift=8)
    return s

class Quality:
    def __init__(self, vae):
        import lpips
        from pytorch_msssim import ssim
        self.vae=vae; self.ssim=ssim
        self.lpips=lpips.LPIPS(net='alex').eval().cuda().requires_grad_(False)
        files=[Path.home()/'.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth',Path(lpips.__file__).parent/'weights/v0.1/alex.pth']
        (ROOT/'results/quality_provenance.json').write_text(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,lpips='AlexNet v0.1, full resolution, mean over 17 frames',weights={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))

    @torch.no_grad()
    def decode(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=self.vae.decode([x.reshape(16,5,60,104).cuda()])[0]
        return ((v.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).contiguous().cpu().numpy()

    @staticmethod
    def yuv(rgb):
        return subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','832x480','-r','16','-i','pipe:0','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709','-pix_fmt','yuv420p','-f','rawvideo','pipe:1'],input=rgb.tobytes(),capture_output=True,check=True).stdout

    @torch.no_grad()
    def compare(self,ref,img):
        ya=np.frombuffer(self.yuv(ref),np.uint8).reshape(17,-1)[:,:480*832].astype(np.float64)
        yb=np.frombuffer(self.yuv(img),np.uint8).reshape(17,-1)[:,:480*832].astype(np.float64)
        def ps(m): return float(10*np.log10(255**2/max(float(m),1e-30)))
        ss=[]; lp=[]
        for ra,rb in zip(ref,img):
            a=torch.from_numpy(ra.copy()).permute(2,0,1)[None].float().cuda()
            b=torch.from_numpy(rb.copy()).permute(2,0,1)[None].float().cuda()
            ss.append(self.ssim(a,b,data_range=255,size_average=True).item())
            lp.append(self.lpips(a/127.5-1,b/127.5-1).item())
        return dict(psnr_y=ps(np.mean((ya-yb)**2)),psnr_rgb=ps(np.mean((ref.astype(float)-img.astype(float))**2)),ssim=float(np.mean(ss)),lpips=float(np.mean(lp)))

class Engine:
    def __init__(self):
        from p0_export_trajectory import wm,sdpa,WanT2V,WAN_CONFIGS
        wm.flash_attention=sdpa
        self.pipe=WanT2V(WAN_CONFIGS['t2v-1.3B'],'/mnt/data_hdd/models/Wan2.1-T2V-1.3B',t5_cpu=False)

    @torch.no_grad()
    def context(self,prompt):
        p=self.pipe
        p.text_encoder.model.cuda()
        self.c=p.text_encoder([prompt],p.device)
        self.u=p.text_encoder([p.sample_neg_prompt],p.device)
        p.text_encoder.model.cpu(); torch.cuda.empty_cache()
        p.model.cuda()

    @torch.no_grad()
    def run(self,seed,n=20,skip=(),clean=None,k=None,receiver_seed=None):
        s=scheduler(n)
        generator=torch.Generator(device='cuda').manual_seed(seed if receiver_seed is None else receiver_seed)
        noise=torch.randn((16,5,60,104),device='cuda',dtype=torch.float32,generator=generator)
        if clean is None:
            z=noise[None]
        else:
            # Reinitialize multistep history: receiver never inherits sender states.
            source=scheduler(20)
            sigma=source.sigmas[k-1]
            if n==20-k+1:
                ts=source.timesteps[k-1:]
                s=scheduler(20)
                s.timesteps=ts
                s.sigmas=source.sigmas[k-1:]
                s.num_inference_steps=len(ts)
            else:
                # Explicit linear sigma grid including sender noise level and zero.
                sigmas=torch.linspace(float(sigma),0,n+1)
                s=scheduler(n)
                s.sigmas=sigmas.to('cpu')
                s.timesteps=(sigmas[:-1]*1000).to('cuda').to(torch.int64)
            z=(1-float(sigma))*clean.cuda()+float(sigma)*noise[None]
        previous=None; times=[]; calls=0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for i,t in enumerate(s.timesteps):
                torch.cuda.synchronize(); start=time.perf_counter()
                if i+1 not in skip:
                    ct=self.pipe.model([z[0]],t=t[None],context=self.c,seq_len=7800)[0]
                    ut=self.pipe.model([z[0]],t=t[None],context=self.u,seq_len=7800)[0]
                    previous=ut+6*(ct-ut); calls+=2
                assert previous is not None
                z=s.step(previous[None],t,z,return_dict=False,generator=generator)[0]
                torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000)
        return z.float().cpu(),dict(dit_forward_calls=calls,denoising_ms=sum(times),step_ms=times)
