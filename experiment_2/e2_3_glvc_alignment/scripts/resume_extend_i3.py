import sys,json,time,random
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'))
from diagnose import Intra,records,tensor,frame,restore_state,save,atomic_torch,sha

def run():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;out=R/'artifacts/resume_baselines/I3_50k';out.mkdir(parents=True,exist_ok=True);target=50000;source=R/'artifacts/A0_10k_l16/step10000.pt';latest=out/'latest.pt';old=torch.load(latest if latest.exists() else source,map_location='cpu',weights_only=True);m=Intra('I3').cuda();restore_state(m,old['state']);main=[p for n,p in m.named_parameters() if not n.endswith('.quantiles')];aux=[p for n,p in m.named_parameters() if n.endswith('.quantiles')];opt=torch.optim.Adam(main,lr=.0003);ao=torch.optim.Adam(aux,lr=.001);opt.load_state_dict(old['optimizer']);ao.load_state_dict(old['aux_optimizer'])
    for group in opt.param_groups:group['lr']=.0003
    torch.set_rng_state(old['rng']);torch.cuda.set_rng_state_all(old['cuda_rng']);startstep=old['step'];xs=[tensor(r).cuda() for r in records()[0]];curve=old.get('curve',[]);elapsed=old.get('elapsed',0.);start=time.time();m.train()
    for step in range(startstep+1,target+1):
        x=xs[(step-1)%42];opt.zero_grad();ao.zero_grad();rec,bits,sc=frame(m,x,'noise');rate=sum(bits)/x.numel();dist=(rec-x).square().mean();loss=rate+16*dist;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(main,1.);opt.step();ao.zero_grad();al=m.eb.loss();al.backward();ao.step()
        if step%500==0:
            row=dict(step=step,rate=rate.item(),latent_mse=dist.item(),seconds=elapsed+time.time()-start);curve.append(row);save(out/'curve.json',curve);print(json.dumps(row),flush=True)
            state=dict(state=m.state_dict(),kind='A0',step=step,optimizer=opt.state_dict(),aux_optimizer=ao.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),curve=curve,elapsed=elapsed+time.time()-start);atomic_torch(latest,state)
            if step in (20000,30000,50000):atomic_torch(out/f'step{step}.pt',state)
    m.cpu().eval();m.update();atomic_torch(out/'model.pt',dict(kind='A0',state=m.state_dict(),config=dict(lambda_z=16,steps=target,source=str(source),lr_after_10k=.0003)));save(out/'training.json',dict(steps=target,additional_steps=target-10000,source_sha256=sha(source),seconds=elapsed+time.time()-start,optimizer_resumed=True,aux_optimizer_resumed=True,rng_resumed=True,lambda_z=16,quantization='noise',curve=curve));save(R/'metrics/baseline_extension.json',dict(state='complete',checkpoint=str(out/'model.pt'),total_steps=target))
if __name__=='__main__':run()
