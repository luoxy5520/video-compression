import argparse,json,time,sys,subprocess
from pathlib import Path
import torch
from codec_temporal import make,sha,encode
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'experiment_2/training_diagnosis/scripts'))
from common import tensor,save,atomic_torch

def records():
    rows=json.loads((R.parent/'experiment_2/dataset_manifest.json').read_text())['records']
    train=[r for r in rows if r['role']=='train_candidate' and r['exists']];dev=[r for r in rows if r['role']=='historical_development' and r['exists']]
    assert len(train)==42 and len(dev)==18 and not ({r['group'] for r in train}&{r['group'] for r in dev});return train,dev

def train(group,lam,steps,smoke=False):
    torch.set_num_threads(4);torch.manual_seed(20261202);torch.cuda.manual_seed_all(20261202);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    tr,dv=records();selected=dv[:1] if smoke else tr;xs=[tensor(r).cuda() for r in selected];assert all(list(x.shape)==[5,16,60,104] for x in xs)
    name='smoke' if smoke else f'{group}_lambda{lam}';folder=R/'artifacts'/name;folder.mkdir(parents=True,exist_ok=True)
    m=make(group).cuda().train();main=[p for n,p in m.named_parameters() if not n.endswith('.quantiles')];aux=[p for n,p in m.named_parameters() if n.endswith('.quantiles')];assert not ({id(p) for p in main}&{id(p) for p in aux})
    opt=torch.optim.Adam(main,lr=.001);ao=torch.optim.Adam(aux,lr=.001);curve=[];grad={};start=time.time()
    for step in range(steps):
        x=xs[step%len(xs)];opt.zero_grad();ao.zero_grad();rec,rate=m(x);mse=(rec-x).square().mean();loss=rate+lam*mse;assert torch.isfinite(loss);loss.backward()
        for n,p in m.named_parameters():
            if p.grad is not None and (smoke or (step+1)%100==0):
                assert torch.isfinite(p.grad).all(),n
                grad[n]=max(grad.get(n,0),p.grad.abs().max().item())
        torch.nn.utils.clip_grad_norm_(main,1.);opt.step();ao.zero_grad()
        # Auxiliary objective touches only entropy bottleneck parameters. Main optimizer is never stepped on it.
        al=m.eb.loss();al.backward();ao.step()
        if (step+1)%100==0:
            row=dict(step=step+1,loss=loss.item(),latent_mse=mse.item(),rate=rate.item(),seconds=time.time()-start);curve.append(row);print(name,json.dumps(row),flush=True)
        if (step+1)%500==0 or step+1==steps:
            atomic_torch(folder/'training.pt',dict(step=step+1,group=group,state=m.state_dict(),main_optimizer=opt.state_dict(),aux_optimizer=ao.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    m.cpu().eval();m.update();ck=folder/'model.pt';atomic_torch(ck,dict(group=group,state=m.state_dict(),lambda_z=lam,steps=steps,seed=20261202))
    save(folder/'training.json',dict(group=group,lambda_z=lam,steps=steps,seed=20261202,parameters=sum(p.numel() for p in m.parameters()),curve=curve,grad_max=grad,train_records=selected,context_gradient='detached hard quantized reconstruction; STE current frame',checkpoint_sha256=sha(ck),seconds=time.time()-start))
    if smoke:
        x=xs[0].cpu();st=encode(folder/'sequence.bin',m,x,sha(ck));subprocess.run([sys.executable,str(R/'codec_temporal.py'),str(ck),str(folder/'sequence.bin'),str(folder/'decoded.pt')],check=True);z=torch.load(folder/'decoded.pt',weights_only=True)
        with torch.no_grad():expected,_=m(x)
        err=(expected-z).abs().max().item();assert torch.allclose(expected,z,atol=1e-6,rtol=0),err
        for prefix in ('intra_in','inter_in','prior_fusion','ha','hs'):assert any(v>0 for n,v in grad.items() if n.startswith(prefix)),prefix
        save(R/'results/gate1.json',dict(pass_gate=True,**st,torch_equal=torch.equal(expected,z),max_error=err,independent_process=True,gradients=grad))
    return ck
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['G0','G1','G2'],default='G2');p.add_argument('--lambda-z',type=int,default=128);p.add_argument('--steps',type=int,default=2000);p.add_argument('--smoke',action='store_true');a=p.parse_args();train(a.group,a.lambda_z,100 if a.smoke else a.steps,a.smoke)
