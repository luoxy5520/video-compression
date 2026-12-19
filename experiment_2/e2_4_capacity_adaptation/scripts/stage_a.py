"""E2.4 first gate: actual Final baseline, no-quant upper bounds, controlled capacity screen."""
import os,sys,json,time,hashlib,csv,subprocess,traceback,copy
from pathlib import Path
import torch
from torch import nn
R=Path(__file__).resolve().parents[1]; E=R.parent.parent; H=R.parent/'e2_3_glvc_alignment'
os.environ['TORCH_HOME']=str(H/'artifacts/perceptual_weights')
sys.path[:0]=[str(H/'models'),str(H/'scripts'),str(R.parent/'training_diagnosis/scripts')]
from resume_codec import load,encode,decode,digest
from diagnose import records,tensor,sha,restore_state

def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def ck_save(p,obj):
    t=Path(str(p)+'.tmp');torch.save(obj,t);t.replace(p)
def table(rows):
    p=R/'metrics/capacity_upper_bound.csv';keys=sorted(set().union(*(r.keys() for r in rows)))
    with p.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def unquant(m,x):
    state=None;out=[];ys=[]
    for t,f in enumerate(x.split(1)):
        ctx=m.ctx(state,f.new_zeros(1,32,(f.shape[-2]+1)//2,(f.shape[-1]+1)//2));y=m.analysis(f,ctx,t);z,feat=m.synthesis(y,ctx,t,x.shape[-2:]);state=m.update_state(state,feat);out.append(z);ys.append(y)
    return torch.cat(out),torch.cat(ys)
class Capacity(nn.Module):
    def __init__(self,c,stride):
        super().__init__();self.ga=nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.GELU(),nn.Conv2d(32,c,3,stride=stride,padding=1))
        self.gs=nn.Sequential(nn.ConvTranspose2d(c,32,4,2,1) if stride==2 else nn.Conv2d(c,32,3,padding=1),nn.GELU(),nn.Conv2d(32,16,3,padding=1))
    def forward(self,x):
        y=self.ga(x);return self.gs(y),y

def setup():
    for d in ('configs','manifests','checkpoints','bitstreams','logs','metrics','figures','profiling','audits'): (R/d).mkdir(parents=True,exist_ok=True)
    tr,dv=records(); assert not {r['path'] for r in tr}&{r['path'] for r in dv}
    selection=json.loads((H/'metrics/final_model_selection.json').read_text());source=Path(selection['selected']['checkpoint'])
    # The final catalog is authoritative, including any late development-only selection.
    catalog=json.loads((H/'metrics/test_catalog.json').read_text())['cases'];case=next(c for c in catalog if c['model']=='Final' and c['point']==1.0);source=Path(case['source'])
    files=list(H.rglob('*.py'))+list(H.rglob('*.pt'))+list(H.rglob('*.bin'))
    audit=R/'audits/historical_hashes.json'
    if not audit.exists():save(audit,{str(p):sha(p) for p in files})
    manifest=R/'manifests/train_dev.json'
    if not manifest.exists():save(manifest,dict(train=[dict(r,sha256=sha(r['path'])) for r in tr],development=[dict(r,sha256=sha(r['path'])) for r in dv]))
    m,c=load(source);save(R/'configs/stage_a.json',dict(source=str(source),source_sha256=sha(source),model=c['config'],seed=20261203,steps=2000,lr=.001,hidden_width=32,capacity_init='same seed, scratch all variants',a4_init='Final warm start',train_count=len(tr),dev_count=len(dv),quant_step_definition='analysis / q; synthesis * q; larger q coarser',rate_definition='bits per latent element; historical loss=rate+lambda*MSE; larger lambda favors distortion',server_git_commit=None,local_checkout_commit='22b0a70a1d2a758b6691ae4c3157a39a121ada18',local_commit_matches_server=False))
    return tr,dv,source

def child(source,stream,out):
    m,_=load(source);z,tr=decode(stream,m,sha(source));ck_save(out,dict(z=z,trace=tr))

def run():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    tr,dv,source=setup();xs=[tensor(r).cuda() for r in tr];dev=[tensor(r).cuda() for r in dv];rows=json.loads((R/'metrics/stage_a_rows.json').read_text()) if (R/'metrics/stage_a_rows.json').exists() else []
    def record(row):
        rows.append(row);save(R/'metrics/stage_a_rows.json',rows);table(rows)
    def done(id,i):return any(r['experiment']==id and r['video']==i for r in rows)
    from pixels import vae,rgb,decode as vdecode
    from resume_test_worker import quality
    import lpips
    from DISTS_pytorch import DISTS
    v=vae();lp=lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False);di=DISTS().cuda().eval().requires_grad_(False)
    def image(x):return rgb(vdecode(v,x))
    refs={}
    def evaluate(id,m,forward,mode='no_quant_no_rate'):
        m.eval()
        with torch.no_grad():
            for i,x in enumerate(dev):
                if done(id,i):continue
                if i not in refs:refs[i]=image(x)
                z,y=forward(m,x);q=quality(refs[i],image(z),lp,di);var=y.var((0,2,3),unbiased=False)
                record(dict(experiment=id,video=i,role='development',mode=mode,latent_mse=(z-x).square().mean().item(),latent_mae=(z-x).abs().mean().item(),y_shape=str(list(y.shape)),y_variance=y.var().item(),active_channel_fraction=(var>1e-6).float().mean().item(),y_round_mse=(y-y.round()).square().mean().item(),actual_bytes=None,**{k:v for k,v in q.items() if not isinstance(v,list)}))
    m,_=load(source)
    for i,xg in enumerate(dev):
        if done('A2',i):continue
        x=xg.cpu();stream=R/f'bitstreams/A2_dev{i:02d}.bin';st,z=encode(stream,m,x,sha(source));out=R/f'bitstreams/A2_dev{i:02d}_decoded.pt'
        subprocess.run([sys.executable,__file__,'decode',str(source),str(stream),str(out)],check=True)
        d=torch.load(out,weights_only=True);assert torch.equal(z,d['z']) and st['trace']==d['trace'];ck_save(R/f'bitstreams/A1_dev{i:02d}.pt',x);assert torch.equal(x,torch.load(R/f'bitstreams/A1_dev{i:02d}.pt',weights_only=True))
        with torch.no_grad():
            refs[i]=image(xg);q=quality(refs[i],image(z.cuda()),lp,di)
        record(dict(experiment='A0',video=i,role='development',mode='reference',psnr_y='reference (infinity)',psnr_rgb='reference (infinity)',latent_mse=0,actual_bytes=None))
        record(dict(experiment='A1',video=i,role='development',mode='lossless_serialization',latent_mse=0,psnr_y='reference (infinity)',actual_bytes=(R/f'bitstreams/A1_dev{i:02d}.pt').stat().st_size))
        record(dict(experiment='A2',video=i,role='development',mode='real_rans',latent_mse=(z-x).square().mean().item(),actual_bytes=st['actual_bytes'],main_bytes=st['main_bytes'],hyper_bytes=st['hyper_bytes'],metadata_bytes=st['metadata_bytes'],independent_process=True,symbols_cdf_memory_exact=True,stream_sha256=sha(stream),**{k:v for k,v in q.items() if not isinstance(v,list)}));print('BASELINE',i,flush=True)
    m.cuda();evaluate('A3',m,unquant)
    for id,c,s in [('A4',32,2),('C0',32,2),('C1',64,2),('C2',96,2),('C3',16,1),('C4',32,1),('OVERFIT',32,2)]:
        torch.manual_seed(20261203);torch.cuda.manual_seed_all(20261203)
        if id=='A4':m,_=load(source);m.cuda();forward=unquant
        else:m=Capacity(c,s).cuda();forward=lambda m,x:m(x)
        opt=torch.optim.Adam(m.parameters(),lr=.001);p=R/f'checkpoints/{id}_latest.pt';start=0;elapsed=0;curve=[]
        if p.exists():
            old=torch.load(p,weights_only=True);m.load_state_dict(old['state']);opt.load_state_dict(old['optimizer']);start=old['step'];elapsed=old['seconds'];curve=old['curve'];torch.set_rng_state(old['rng']);torch.cuda.set_rng_state_all(old['cuda_rng'])
        began=time.time();torch.cuda.reset_peak_memory_stats();m.train()
        for step in range(start+1,2001):
            x=xs[0] if id=='OVERFIT' else xs[(step-1)%len(xs)];opt.zero_grad(set_to_none=True);z,y=forward(m,x);loss=(z-x).square().mean();assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None);torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if step%100==0 or step==1:
                with torch.no_grad():d=torch.stack([(forward(m,a)[0]-a).square().mean() for a in dev]).mean().item()
                row=dict(step=step,train_latent_mse=loss.item(),dev_latent_mse=d,seconds=elapsed+time.time()-began);curve.append(row);save(R/f'metrics/{id}_curve.json',curve);print(id,json.dumps(row),flush=True)
            if step%100==0 or step==2000:ck_save(p,dict(state=m.state_dict(),optimizer=opt.state_dict(),step=step,seconds=elapsed+time.time()-began,curve=curve,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        evaluate(id,m,forward)
        save(R/f'metrics/{id}_complete.json',dict(step=2000,checkpoint_sha256=sha(p),parameters=sum(p.numel() for p in m.parameters()),peak_cuda_bytes=torch.cuda.max_memory_allocated(),seconds=curve[-1]['seconds'],gpu_hours=curve[-1]['seconds']/3600,mode='no_quant_no_rate; NOT a compressed stream'))
    before=json.loads((R/'audits/historical_hashes.json').read_text());changed=[p for p,h in before.items() if not Path(p).exists() or sha(p)!=h];assert not changed,changed
    save(R/'audits/audit_summary.json',dict(historical_files_unchanged=True,files=len(before),a2_independent_decode=True))
    save(R/'metrics/finish_pipeline.json',dict(state='stage_a_initial_screen_complete',complete=False,pending=['A5 uniform+rANS','low_loss_quantization','rate_weight_sweep','10k decision','B-F'],reason='stage gate requires reviewing measured upper bounds'))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='decode':child(*sys.argv[2:])
    else:
        try:run()
        except Exception:
            save(R/'metrics/finish_pipeline.json',dict(state='failed',complete=False,traceback=traceback.format_exc()));raise
