import sys,json,subprocess
from pathlib import Path
import torch
from codec_temporal import load,sha,encode
from train_temporal import records,R
sys.path.insert(0,str(R.parent/'experiment_2/training_diagnosis/scripts'))
from pixels import vae,rgb,quality,decode as vae_decode
from common import tensor,save,csvsave
from pytorch_msssim import ssim

def evaluate(ck):
    torch.set_num_threads(4);m,c=load(ck);name=Path(ck).parent.name;out=R/'results'/name;out.mkdir(parents=True,exist_ok=True);v=vae();rows=[]
    for i,r in enumerate(records()[1]):
        leaf=R/'artifacts'/name/f'dev{i:02d}';leaf.mkdir(exist_ok=True);x=tensor(r);st=encode(leaf/'sequence.bin',m,x,sha(ck));subprocess.run([sys.executable,str(R/'codec_temporal.py'),str(ck),str(leaf/'sequence.bin'),str(leaf/'decoded.pt')],check=True);z=torch.load(leaf/'decoded.pt',weights_only=True)
        with torch.no_grad():
            expected,_=m(x);err=(expected-z).abs().max().item();assert torch.allclose(expected,z,atol=1e-6,rtol=0),err
            ref=rgb(vae_decode(v,x));image=rgb(vae_decode(v,z));q=quality(ref,image);score=ssim(torch.from_numpy(ref.copy()).permute(0,3,1,2).float(),torch.from_numpy(image.copy()).permute(0,3,1,2).float(),data_range=255).item()
        row=dict(method=name,video=r['path'],group=r['group'],**st,latent_mse=(z-x).square().mean().item(),latent_mse_per_slice=(z-x).square().mean((1,2,3)).tolist(),**q,ssim_rgb=score,forward_equal=torch.equal(expected,z),max_error=err,independent_process=True,checkpoint_sha256=sha(ck));rows.append(row);save(out/'rows.json',rows);print(name,i,q['psnr_y'],flush=True)
    csvsave(out/'rows.csv',[{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows]);del v;torch.cuda.empty_cache()
if __name__=='__main__':evaluate(sys.argv[1])
