import sys,json,time,argparse,hashlib,os,random,shutil
from pathlib import Path
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parents[1];os.environ['TORCH_HOME']=str(R/'artifacts/perceptual_weights');sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'));sys.path.insert(0,str(R.parent/'training_diagnosis/scripts'))
from resume_codec import load
from resume_train import configure
from diagnose import records,tensor,save,atomic_torch,restore_state,sha
from pixels import vae
from vae_differentiable import decode_full

def fingerprint(v):
    h=hashlib.sha256()
    for n,p in v.model.named_parameters():h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def run(a):
    torch.set_num_threads(4);torch.manual_seed(20261203);torch.cuda.manual_seed_all(20261203);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    out=R/'artifacts/resume'/a.mode;out.mkdir(exist_ok=True);latest=out/'latest.pt'
    if (out/'training.json').exists() and json.loads((out/'training.json').read_text())['steps']>=a.steps:return
    if (out/'model.pt').exists():
        previous=json.loads((out/'training.json').read_text())['steps'];snapshot=out/f'screen{previous}'
        if not snapshot.exists():
            snapshot.mkdir()
            for p in list(out.iterdir()):
                if p.name.startswith('dev') and p.is_dir():shutil.copytree(p,snapshot/p.name)
                elif p.is_file() and (p.suffix=='.json' or p.name=='model.pt'):shutil.copy2(p,snapshot/p.name)

    m,c=load(a.source);m.cuda().train();main,aux=configure(m,'B');opt=torch.optim.Adam(main,lr=1e-5);ao=torch.optim.Adam(aux,lr=.001) if aux else None;v=vae();v.model.requires_grad_(False);vae_hash=fingerprint(v);perceptual=None
    if a.mode in ('F2','F3'):
        import lpips
        perceptual=lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
    xs=[tensor(r).cuda() for r in records()[0]];cache={};curve=[];weights=None;startstep=0;elapsed=0;start=time.time();torch.cuda.reset_peak_memory_stats()
    if latest.exists():
        old=torch.load(latest,map_location='cpu',weights_only=True);assert old['source']==a.source;restore_state(m,old['state']);opt.load_state_dict(old['optimizer'])
        if ao:ao.load_state_dict(old['aux_optimizer'])
        torch.set_rng_state(old['rng']);torch.cuda.set_rng_state_all(old['cuda_rng']);startstep=old['step'];weights=old['weights'];curve=old['curve'];elapsed=old['elapsed']
    for step in range(startstep+1,a.steps+1):
        i=(step-1)%42;x=xs[i]
        if i not in cache:
            with torch.no_grad():cache[i]=decode_full(v,x.permute(1,0,2,3)[None],False).cpu()
        reference=cache[i].cuda();opt.zero_grad(set_to_none=True)
        if ao:ao.zero_grad(set_to_none=True)
        rec,rate,info=m(x,bptt=5);latent=(rec-x).square().mean();image=decode_full(v,rec.permute(1,0,2,3)[None],True);pixel=(image-reference).square().mean();terms={'pixel':pixel}
        if perceptual is not None:
            # Training-only downsampling; final metrics use full-resolution frames.
            im=F.interpolate(image[0].permute(1,0,2,3),size=(148,256),mode='bilinear',align_corners=False);ref=F.interpolate(reference[0].permute(1,0,2,3),size=(148,256),mode='bilinear',align_corners=False);terms['lpips']=perceptual(im,ref).mean()
        if a.mode=='F3':terms['temporal']=((image[:,:,1:]-image[:,:,:-1])-(reference[:,:,1:]-reference[:,:,:-1])).square().mean()
        if weights is None:
            base=(32*(rec-x)/x.numel()).norm().item();weights={};norms={}
            for key,value in terms.items():
                g=torch.autograd.grad(value,rec,retain_graph=True)[0];norms[key]=g.norm().item();ratio=.5 if key=='pixel' else .25;weights[key]=max(1e-4,min(1e4,ratio*base/max(norms[key],1e-12)))
            save(out/'gradient_calibration.json',dict(weights=weights,gradient_norms=norms,weighted_latent_grad_norm=base,criterion='initial reconstruction gradient norms: pixel 0.5, LPIPS 0.25, temporal 0.25 relative to latent RD',vae_parameters_frozen=True,reference='same frozen VAE FP32 causal decode of uncompressed latent',lpips_training_size=[148,256]))
        loss=rate+16*latent+sum(weights[k]*t for k,t in terms.items());assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all() for p in main if p.grad is not None);assert all(p.grad is None for p in v.model.parameters());torch.nn.utils.clip_grad_norm_(main,1.);opt.step()
        if ao:ao.zero_grad();al=m.hyper_modules()[2].loss();al.backward();ao.step()
        if step%5==0 or step==1:
            row=dict(step=step,rate=rate.item(),latent_mse=latent.item(),**{k:t.item() for k,t in terms.items()},loss=loss.item(),seconds=elapsed+time.time()-start);curve.append(row);save(out/'curve.json',curve);print(a.mode,json.dumps(row),flush=True)
        del image,reference,terms,loss,rec,info,latent,pixel
        if step%5==0 or step==a.steps:
            state=dict(state=m.state_dict(),config=c['config'],source=a.source,step=step,optimizer=opt.state_dict(),aux_optimizer=ao.state_dict() if ao else None,weights=weights,curve=curve,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),elapsed=elapsed+time.time()-start);atomic_torch(latest,state)
            if step in (50,100,250,500,a.steps):atomic_torch(out/f'step{step}.pt',state)
    assert fingerprint(v)==vae_hash;save(out/'vae_integrity.json',dict(unchanged=True,parameter_sha256=vae_hash,vae_gradients_none=True,codec_receives_pixel_gradient=True));m.cpu().eval();m.update();atomic_torch(out/'model.pt',dict(config=c['config'],state=m.state_dict(),training=dict(stage='B',mode=a.mode,source=a.source,steps=a.steps)));save(out/'config.json',dict(model=c['config'],training=vars(a)));save(out/'training.json',dict(steps=a.steps,stage=a.mode,seconds=elapsed+time.time()-start,parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),curve=curve,weights=weights,source_sha256=sha(a.source),peak_cuda_bytes=torch.cuda.max_memory_allocated(),vae_parameter_sha256=vae_hash))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['F1','F2','F3'],required=True);p.add_argument('--source',required=True);p.add_argument('--steps',type=int,default=50);run(p.parse_args())
