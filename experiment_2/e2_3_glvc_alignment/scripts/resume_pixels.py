import sys,json,time
from pathlib import Path
import numpy as np,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));sys.path.insert(0,str(R.parent/'training_diagnosis/scripts'))
from diagnose import save,tensor
from pixels import vae,rgb,quality,decode as vae_decode
from pytorch_msssim import ssim
v=None;refs={}
with torch.no_grad():
    for f in sorted((R/'artifacts/resume').glob('*/evaluation.json')):
        rows=json.loads(f.read_text());out=f.parent/'pixels.json'
        if len(rows)!=18:continue
        if out.exists() and len(json.loads(out.read_text()))==18:continue
        ck=torch.load(f.parent/'model.pt',map_location='cpu',weights_only=True);base=Path(ck['config']['base']).parent;old=json.loads((base/'pixels.json').read_text());oldmap={r['video']:r for r in old};result=[]
        for i,row in enumerate(rows):
            if row['reconstruction_equal_to_base']:
                ref=oldmap[row['video']];q={k:ref[k] for k in ('psnr_y','psnr_rgb','ssim_rgb','per_frame_psnr_y','last4_psnr_y')};origin='exact reconstruction equality; reused base pixel metrics'
            else:
                if v is None:v=vae()
                x=tensor(dict(path=row['video']));image=rgb(vae_decode(v,torch.load(f.parent/f'dev{i:02d}/decoded.pt',weights_only=True)))
                if row['video'] not in refs:refs[row['video']]=rgb(vae_decode(v,x))
                ref=refs[row['video']];q=quality(ref,image);q['ssim_rgb']=ssim(torch.from_numpy(ref.copy()).permute(0,3,1,2).float(),torch.from_numpy(image.copy()).permute(0,3,1,2).float(),data_range=255).item();origin='fresh frozen Wan VAE evaluation'
            result.append(dict(**row,**q,pixel_origin=origin));save(out,result)
        print(f.parent.name,'PIXELS',len(result),flush=True)
