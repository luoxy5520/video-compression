import sys,json,time
from pathlib import Path
import torch
import numpy as np,hashlib
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parent.parent/'experiment_2/training_diagnosis/scripts'))
from common import tensor,save
from pixels import vae,decode,rgb,quality
from pytorch_msssim import ssim
v=vae();torch.set_num_threads(4)
# Freeze weights; evaluation only. No pixel-domain training in Gate A.
for p in v.model.parameters():p.requires_grad_(False)
refs={};cache=R/'artifacts/reference_rgb';cache.mkdir(exist_ok=True)
with torch.no_grad():
    for path in sorted((R/'artifacts').glob('*/evaluation.json')):
        rows=json.loads(path.read_text());out=path.parent/'pixels.json'
        if len(rows)!=18 or out.exists():continue
        result=[]
        for i,row in enumerate(rows):
            if row['video'] not in refs:
                key=hashlib.sha256(row['video'].encode()).hexdigest();cached=cache/(key+'.npy')
                if cached.exists():refs[row['video']]=np.load(cached)
                else:
                    x=tensor(dict(path=row['video']));refs[row['video']]=rgb(decode(v,x));np.save(cached,refs[row['video']])
            ref=refs[row['video']];rec=torch.load(path.parent/f'dev{i:02d}/decoded.pt',weights_only=True);im=rgb(decode(v,rec));q=quality(ref,im);score=ssim(torch.from_numpy(ref.copy()).permute(0,3,1,2).float(),torch.from_numpy(im.copy()).permute(0,3,1,2).float(),data_range=255).item();result.append(dict(**row,**q,ssim_rgb=score));save(out,result);print(path.parent.name,i,q['psnr_y'],flush=True)
