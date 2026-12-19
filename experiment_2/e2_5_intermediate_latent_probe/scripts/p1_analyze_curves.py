"""Decode saved probes, evaluate quality, and export frames for visual review."""
import json
from pathlib import Path
import torch
from p0_export_trajectory import ROOT, WAN, save
from probe_runtime import Quality
from wan.modules.vae import WanVAE

def main():
    torch.set_num_threads(4)
    q=Quality(WanVAE(vae_pth='/mnt/data_hdd/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth',device='cuda'))
    rows=[]; gates=[]
    from PIL import Image
    for complete in sorted((ROOT/'results/trajectories').glob('*/complete.json')):
        folder=complete.parent; sid=folder.name
        target=ROOT/'results/quality'/sid;target.mkdir(parents=True,exist_ok=True)
        if (target/'rows.json').exists():
            rows.extend(json.loads((target/'rows.json').read_text()));gates.append(json.loads((target/'gate.json').read_text()));continue
        reference=q.decode(torch.load(folder/'final_latent.pt',weights_only=True))
        old=q.decode(torch.load(json.loads(complete.read_text())['source']['path'],map_location='cpu',weights_only=True))
        import numpy as np
        gate=dict(sample=sid,**q.compare(old,reference))
        source=json.loads(complete.read_text())['source']
        historical=Path(source['reference']).read_bytes()
        current=q.yuv(reference)
        hy=np.frombuffer(historical,np.uint8).reshape(17,-1)[:,:832*480].astype(float)
        cy=np.frombuffer(current,np.uint8).reshape(17,-1)[:,:832*480].astype(float)
        mse=float(np.mean((hy-cy)**2))
        gate.update(historical_raw_y_max_abs=float(np.max(np.abs(hy-cy))),historical_raw_psnr_y=float(10*np.log10(255**2/max(mse,1e-30))))
        save(target/'gate.json',gate);gates.append(gate)
        np.save(target/'reference_rgb.npy',reference)
        batch=[]; frames=[]
        for k in (4,6,8,10,12,14,16,20):
            image=q.decode(torch.load(folder/f'x0_hat_{k:02d}.pt',weights_only=True))
            import subprocess
            subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','832x480','-r','16','-i','pipe:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(target/f'k{k:02d}_preview.mp4')],input=image.tobytes(),check=True)
            batch.append(dict(sample=sid,k=k,**q.compare(reference,image)))
            frames.append(np.concatenate([image[t] for t in (0,8,16)],axis=1))
        frames.append(np.concatenate([reference[t] for t in (0,8,16)],axis=1))
        fig=ROOT/'figures';fig.mkdir(exist_ok=True)
        Image.fromarray(np.concatenate(frames,axis=0)).resize((1248,2160)).save(fig/f'{sid}_frames.png')
        save(target/'rows.json',batch);rows.extend(batch);print(sid,'P1 COMPLETE',flush=True)
    save(ROOT/'results/p1_quality.json',rows);save(ROOT/'results/gate0_pixel_quality.json',gates)

if __name__=='__main__':main()
