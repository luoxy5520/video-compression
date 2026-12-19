import sys,json,torch
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'))
from diagnose import load,forward,records,tensor,save
from collections import defaultdict
torch.set_num_threads(4);x=tensor(records()[0][0]);rows=[]
for ck in sorted((R/'artifacts').glob('*/model.pt')):
    if ck.parent.name.startswith('smoke'):continue
    m,c=load(ck);m.train();names=[];ps=[]
    for n,p in m.named_parameters():
        if not n.endswith('.quantiles'):names.append(n);ps.append(p)
    rec,bits,sc=forward(m,x,'ste',c['kind']);rate=sum(bits)/x.numel();dist=(rec-x).square().mean();gr=torch.autograd.grad(rate,ps,retain_graph=True,allow_unused=True);gd=torch.autograd.grad(c['config']['lam']*dist,ps,allow_unused=True);modules=defaultdict(lambda:dict(rate_grad_squared=0.,weighted_dist_grad_squared=0.,parameters=0))
    for n,p,a,b in zip(names,ps,gr,gd):
        v=modules[n.split('.')[0]];v['parameters']+=p.numel();v['rate_grad_squared']+=a.square().sum().item() if a is not None else 0;v['weighted_dist_grad_squared']+=b.square().sum().item() if b is not None else 0
    for v in modules.values():v['rate_grad_norm']=v.pop('rate_grad_squared')**.5;v['weighted_dist_grad_norm']=v.pop('weighted_dist_grad_squared')**.5
    rows.append(dict(model=ck.parent.name,probe='first D42 training video; hard STE',rate=rate.item(),main_rate=bits[0].item()/x.numel(),hyper_rate=bits[1].item()/x.numel(),mse=dist.item(),lambda_mse=c['config']['lam']*dist.item(),modules=modules,scale_min=sc.min().item(),scale_max=sc.max().item(),scale_below_table_fraction=(sc<torch.exp(torch.tensor(-2.2))).float().mean().item(),scale_above_table_fraction=(sc>torch.exp(torch.tensor(5.5))).float().mean().item()));save(R/'metrics/module_diagnostics.json',rows)
