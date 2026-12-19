import sys,json,time,argparse,random,hashlib,os
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import Codec,load,ste
from diagnose import records,tensor,save,atomic_torch,restore_state,sha

def configure(m,stage):
    for p in m.parameters():p.requires_grad_(False)
    modules=[]
    if m.c.get('neural',True):modules+=[m.net,m.context]
    if m.c['history'] in ('memory','two'):modules+=[m.adapt_first,m.adapt]
    if m.c.get('spatial'):modules+=[m.spatial]
    if m.c.get('hyper') and not m.c.get('original'):modules+=list(m.hyper_modules())
    if stage=='B':
        modules += [m.base.ga,m.base.gs]
        if m.c.get('dc'):modules += [m.enc_dc,m.dec_dc]
        if m.c.get('switch'):modules += [m.enc_switch,m.dec_switch]
        if m.c.get('conditional'):modules += [m.enc_cond,m.dec_cond]
    for module in modules:
        for p in module.parameters():p.requires_grad_(True)
    if not m.c.get('original'):
        for n in ('global_mu','global_logscale','slope','bias','res_logscale','hyper_gain'):getattr(m,n).requires_grad_(True)
    main=[p for n,p in m.named_parameters() if p.requires_grad and not n.endswith('.quantiles')];aux=[p for n,p in m.named_parameters() if p.requires_grad and n.endswith('.quantiles')];return main,aux
@torch.no_grad()
def fit(m,xs):
    ys=[m.base.ga(x).round() for x in xs];all_y=torch.cat(ys);a=torch.cat([y[:-1] for y in ys]);b=torch.cat([y[1:] for y in ys]);d=(0,2,3);am=a.mean(d,keepdim=True);bm=b.mean(d,keepdim=True);s=((a-am)*(b-bm)).mean(d,keepdim=True)/a.var(d,keepdim=True,unbiased=False).clamp_min(1e-6);bias=bm-s*am;rs=(b-(s*a+bias).round()).square().mean(d,keepdim=True).sqrt().clamp_min(.111)
    m.global_logscale.copy_(all_y.square().mean(d,keepdim=True).sqrt().clamp_min(.111).log());m.slope.copy_(s);m.bias.copy_(bias);m.res_logscale.copy_(rs.log())
def run(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);random.seed(a.seed);torch.cuda.manual_seed_all(a.seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    cfg=json.loads(Path(a.config).read_text());out=R/'artifacts/resume'/a.name;out.mkdir(parents=True,exist_ok=True);tr,_=records();xs=[tensor(r).cuda() for r in tr];ck=out/'model.pt';resume=out/'latest.pt';startstep=0
    if ck.exists() and json.loads((out/'training.json').read_text())['steps']>=a.steps:print(a.name,'already complete',flush=True);return
    if a.name=='M4_long':
        if resume.exists():
            prior=json.loads((out/'config.json').read_text())['training'];a.init=prior['init'];a.bptt=prior['bptt']
        else:
            candidates=[]
            for window in (2,5):
                source=R/f'artifacts/resume/M4_bptt{window}';ev=json.loads((source/'evaluation.json').read_text());assert len(ev)==18 and all(r['reconstruction_equal_to_base'] for r in ev);candidates.append(dict(window=window,mean_bytes=sum(r['actual_bytes'] for r in ev)/18,checkpoint=str(source/'model.pt')))
            selected=min(candidates,key=lambda r:r['mean_bytes']);a.init=selected['checkpoint'];a.bptt=selected['window'];save(out/'selection.json',dict(candidates=candidates,selected=selected,criterion='lowest actual mean bytes at identical frozen reconstruction on development set'))
    m=Codec(cfg,initialize=True).cuda()
    if a.init:
        old=torch.load(a.init,map_location='cpu',weights_only=True);restore_state(m,old['state'])
    else:fit(m,xs)
    main,aux=configure(m,a.stage);opt=torch.optim.Adam(main,lr=a.lr) if a.steps else None;ao=torch.optim.Adam(aux,lr=.001) if aux else None;curve=[];elapsed=0.;gradient_log=[]
    if resume.exists():
        old=torch.load(resume,map_location='cpu',weights_only=True);assert old['config']==cfg and old['stage']==a.stage;restore_state(m,old['state']);opt.load_state_dict(old['optimizer']);
        if ao and old['aux_optimizer']:ao.load_state_dict(old['aux_optimizer'])
        torch.set_rng_state(old['rng']);torch.cuda.set_rng_state_all(old['cuda_rng']);random.setstate(old['random_rng']);startstep=old['step'];curve=old['curve'];elapsed=old['elapsed'];gradient_log=old['gradient_log']
    save(out/'config.json',dict(model=cfg,training=vars(a),train_count=42,dev_count=18));start=time.time();m.train()
    for step in range(startstep+1,a.steps+1):
        x=xs[(step-1)%42];opt.zero_grad(set_to_none=True)
        if ao:ao.zero_grad(set_to_none=True)
        m.hyper_noise=(a.name=='R4_noise' and step<=a.steps//2)
        rec,rate,info=m(x,bptt=a.bptt);dist=(rec-x).square().mean();loss=rate+(a.lam*dist if a.stage=='B' else 0);assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all() for p in main if p.grad is not None)
        if step in (1,100,a.steps):gradient_log.append(dict(step=step,modules={n.split('.')[0]:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None}))
        torch.nn.utils.clip_grad_norm_(main,1.);opt.step()
        if ao:
            ao.zero_grad();eb=m.hyper_modules()[2];al=eb.loss();al.backward();ao.step()
        if step%100==0 or step==a.steps:
            row=dict(step=step,rate=rate.item(),main_rate=info['main_bits'].sum().item()/x.numel(),hyper_rate=info['hyper_bits'].sum().item()/x.numel(),latent_mse=dist.item(),loss=loss.item(),seconds=elapsed+time.time()-start);curve.append(row);save(out/'curve.json',curve);print(a.name,json.dumps(row),flush=True)
        if step%500==0 or step==a.steps:
            state=dict(state=m.state_dict(),config=cfg,stage=a.stage,step=step,optimizer=opt.state_dict(),aux_optimizer=ao.state_dict() if ao else None,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),random_rng=random.getstate(),curve=curve,elapsed=elapsed+time.time()-start,gradient_log=gradient_log);atomic_torch(resume,state)
            if step in (2000,5000,10000,20000,50000,a.steps):atomic_torch(out/f'step{step}.pt',state)
    m.cpu().eval();m.update();atomic_torch(ck,dict(state=m.state_dict(),config=cfg,training=vars(a)));save(out/'training.json',dict(steps=a.steps,stage=a.stage,seconds=elapsed+time.time()-start,parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),gradients=gradient_log,curve=curve,base_sha256=sha(cfg['base']),checkpoint_sha256=sha(ck),seed=a.seed,bptt=a.bptt,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--name',required=True);p.add_argument('--steps',type=int,default=5000);p.add_argument('--stage',choices=['A','B'],default='A');p.add_argument('--init');p.add_argument('--lr',type=float,default=.001);p.add_argument('--lam',type=float,default=16);p.add_argument('--bptt',type=int,default=1);p.add_argument('--seed',type=int,default=20261203);run(p.parse_args())
