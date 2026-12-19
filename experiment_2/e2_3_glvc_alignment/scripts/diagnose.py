"""E2.3a controlled quantization diagnosis. Historical entropy coder reused unchanged."""
import sys,json,time,argparse,subprocess,hashlib,platform
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1]; E=R.parent.parent
sys.path.insert(0,str(E/'experiment_2_2_unified_tp'))
from codec_temporal import Intra,UnifiedTemporalCodec,encode,sha
from train_temporal import records
sys.path.insert(0,str(E/'experiment_2/training_diagnosis/scripts'))
from common import tensor,save,atomic_torch,restore_state

def quant(x,mode,center=0):
    if mode=='noise':return x+torch.empty_like(x).uniform_(-.5,.5)
    q=(x-center).round()+center
    return x+(q-x).detach() if torch.is_grad_enabled() else q

def frame(m,x,mode,intra=True):
    if intra:y=m.ga(x)
    else:y=m.ga_shared(m.intra_in(x)) # A6 removes inactive context and switch
    z=m.ha(y);zh=quant(z,mode,m.eb._get_medians());pz=m.eb._likelihood(zh.permute(1,0,2,3).reshape(m.channels,1,-1))[0]
    if intra:means=None;scales=m.hs(zh)[...,:y.shape[-2],:y.shape[-1]]+.11
    else:means,scales=m.prior(zh,None,y.shape[-2:])
    yh=quant(y,mode,0 if means is None else means);py=m.gc._likelihood(yh,scales,means=means)
    rec=m.gs(yh) if intra else m.synthesis(yh,None,x.shape[-2:])
    return rec[...,:x.shape[-2],:x.shape[-1]],[-p.clamp_min(1e-9).log2().sum() for p in (py,pz)],scales

def forward(m,x,mode,kind):
    if kind.startswith('A') and kind!='A6' and int(kind[1:])>=3:
        out=[];bits=[0,0];sc=[]
        for f in x.split(1):
            ctx,cp=m.context(torch.zeros_like(f) if out else None,f.shape[-2:]);y=m.ga_shared(m.intra_in(f) if ctx is None else m.inter_in(torch.cat([f,ctx],1)));z=m.ha(y);zh=quant(z,mode,m.eb._get_medians());pz=m.eb._likelihood(zh.permute(1,0,2,3).reshape(m.channels,1,-1))[0];means,scales=m.prior(zh,cp,y.shape[-2:]);yh=quant(y,mode,means);py=m.gc._likelihood(yh,scales,means=means);out.append(m.synthesis(yh,cp,f.shape[-2:]));bits=[bits[i]-p.clamp_min(1e-9).log2().sum() for i,p in enumerate((py,pz))];sc.append(scales)
        return torch.cat(out),bits,torch.cat(sc)
    return frame(m,x,mode,kind!='A6')

class PrunedCodec(UnifiedTemporalCodec):
    def __init__(self):
        super().__init__(zero_context=True)
        for n in ('ctx_net','ctx_prior','inter_in','gs_inter_in'):delattr(self,n)
    def context(self,previous,hw):return None,None

def make(kind):
    if kind=='A6':return PrunedCodec()
    return Intra('I3') if int(kind[1:])<3 else UnifiedTemporalCodec(zero_context=True)
def load(ck):
    c=torch.load(ck,map_location='cpu',weights_only=True);m=make(c['kind']);restore_state(m,c['state']);return m.eval(),c

@torch.no_grad()
def evaluate(ck,limit=18):
    m,c=load(ck);rows=[];out=Path(ck).parent
    prepared=[]
    for i,r in enumerate(records()[1][:limit]):
        x=tensor(r);leaf=out/f'dev{i:02d}';leaf.mkdir(exist_ok=True);st=encode(leaf/'sequence.bin',m,x,sha(ck));prepared.append((r,leaf,st))
    save(out/'decode_jobs.json',[dict(stream=str(leaf/'sequence.bin'),output=str(leaf/'decoded.pt')) for r,leaf,st in prepared])
    subprocess.run([sys.executable,__file__,'--decode-batch',str(ck),str(out/'decode_jobs.json')],check=True)
    for r,leaf,st in prepared:
        x=tensor(r);rec=torch.load(leaf/'decoded.pt',weights_only=True)
        if c['kind'] in ('A0','A1','A2'):expected,bits,sc=frame(m,x,'ste')
        else:expected,bits,sc=forward(m,x,'ste',c['kind'])
        err=(expected-rec).abs().max().item();assert err<2e-6,err
        rows.append(dict(video=r['path'],group=r['group'],**st,latent_mse=(rec-x).square().mean().item(),mse_per_slice=(rec-x).square().mean((1,2,3)).tolist(),estimated_main_bits=bits[0].item(),estimated_hyper_bits=bits[1].item(),scale_min=sc.min().item(),scale_max=sc.max().item(),max_error=err,independent_process=True))
        save(out/'evaluation.json',rows)
    return rows

def train(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    out=R/'artifacts'/a.name;out.mkdir(parents=True,exist_ok=False);save(out/'config.json',vars(a));tr,dv=records();xs=[tensor(r).cuda() for r in tr];m=make(a.kind).cuda().train()
    transfer={}
    if a.init:
        old=torch.load(a.init,map_location='cpu',weights_only=True)['state'];mapping={'intra_in.0.':'ga.0.','ga_shared.':'ga.2.','gs_shared.':'gs.'};state=m.state_dict()
        for n in state:
            src=n
            for dst,source in mapping.items():
                if n.startswith(dst):src=source+n[len(dst):]
            if src in old and old[src].shape==state[n].shape:state[n]=old[src];transfer[n]=src
        m.load_state_dict(state)
    main=[p for n,p in m.named_parameters() if not n.endswith('.quantiles')];aux=[p for n,p in m.named_parameters() if n.endswith('.quantiles')];assert not set(map(id,main))&set(map(id,aux));opt=torch.optim.Adam(main,lr=a.lr);ao=torch.optim.Adam(aux,lr=.001);start=time.time();curve=[];snap={n:p.detach().clone() for n,p in m.named_parameters()};diag=[]
    for step in range(1,a.steps+1):
        x=xs[(step-1)%42];mode='noise' if a.kind in ('A0','A3') or (a.kind in ('A2','A5') and step<=a.steps//2) else 'ste';opt.zero_grad();ao.zero_grad();rec,bits,sc=forward(m,x,mode,a.kind);rate=sum(bits)/x.numel();dist=(rec-x).square().mean();loss=rate+a.lam*dist;assert torch.isfinite(loss)
        if step in (1,100,a.steps):
            params=[p for n,p in m.named_parameters() if p.requires_grad and not n.endswith('.quantiles')];gr=torch.autograd.grad(rate,params,retain_graph=True,allow_unused=True);gd=torch.autograd.grad(a.lam*dist,params,retain_graph=True,allow_unused=True);diag.append(dict(step=step,rate_grad_norm=sum(g.square().sum().item() for g in gr if g is not None)**.5,weighted_dist_grad_norm=sum(g.square().sum().item() for g in gd if g is not None)**.5,scale_min=sc.min().item(),scale_max=sc.max().item()))
        loss.backward();assert all(torch.isfinite(p.grad).all() for p in main if p.grad is not None);torch.nn.utils.clip_grad_norm_(main,1.);opt.step();ao.zero_grad();al=m.eb.loss();al.backward();ao.step()
        if step%100==0:
            row=dict(step=step,mode=mode,rate=rate.item(),main_rate=bits[0].item()/x.numel(),hyper_rate=bits[1].item()/x.numel(),latent_mse=dist.item(),loss=loss.item(),aux_loss=al.item(),seconds=time.time()-start);curve.append(row);save(out/'curve.json',curve);print(a.name,json.dumps(row),flush=True)
        if step in (100,2000,5000,10000,20000,50000,a.steps):atomic_torch(out/f'step{step}.pt',dict(state=m.state_dict(),kind=a.kind,step=step,optimizer=opt.state_dict(),aux_optimizer=ao.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    updates={n:(p.detach()-snap[n]).norm().item() for n,p in m.named_parameters()};m.cpu().eval();m.update();ck=out/'model.pt';atomic_torch(ck,dict(kind=a.kind,state=m.state_dict(),config=vars(a)));save(out/'training.json',dict(config=vars(a),seconds=time.time()-start,parameters=sum(p.numel() for p in m.parameters()),diagnostics=diag,updates=updates,transfer=transfer,checkpoint_sha256=sha(ck),train_records=tr,data_mean=torch.cat(xs).mean().item(),data_std=torch.cat(xs).std().item(),data_absmax=max(x.abs().max().item() for x in xs),peak_cuda_bytes=torch.cuda.max_memory_allocated()));evaluate(ck,a.eval_limit)

if __name__=='__main__':
    torch.set_num_threads(4)
    if len(sys.argv)>1 and sys.argv[1]=='--decode-batch':
        from codec_temporal import decode
        m,c=load(sys.argv[2])
        for job in json.loads(Path(sys.argv[3]).read_text()):torch.save(decode(job['stream'],m,sha(sys.argv[2])),job['output'])
    elif len(sys.argv)>1 and sys.argv[1]=='--decode':
        from codec_temporal import decode
        m,c=load(sys.argv[2]);torch.save(decode(sys.argv[3],m,sha(sys.argv[2])),sys.argv[4])
    else:
        p=argparse.ArgumentParser();p.add_argument('--kind',default='A0');p.add_argument('--name',required=True);p.add_argument('--steps',type=int,default=2000);p.add_argument('--lam',type=float,default=16);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=20261202);p.add_argument('--init');p.add_argument('--eval-limit',type=int,default=18);train(p.parse_args())
