import sys,json,torch
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parent.parent/'experiment_2_2_unified_tp'));sys.path.insert(0,str(R/'scripts'))
from codec_temporal import make
from diagnose import forward
from train_temporal import records
from common import tensor,save
torch.manual_seed(20261202);m=make('G1').cuda().train();x=tensor(records()[0][0]).cuda();p=m.ga_shared.weight
_,rate=m(x);g=torch.autograd.grad(rate,p,allow_unused=True)[0];_,bits,_=forward(m,x,'ste','A4');g2=torch.autograd.grad(sum(bits)/x.numel(),p)[0]
r=dict(historical_rate_grad_norm=g.norm().item(),corrected_rate_grad_norm=g2.norm().item(),historical_zero=bool((g==0).all()),corrected_nonzero=bool((g2!=0).any()));save(R/'metrics/gradient_probe.json',r);print(json.dumps(r));assert r['corrected_nonzero'] and g2.norm()>g.norm();r['note']='Historical encoder rate gradients are attenuated, not necessarily exactly zero: means/scale paths remain.';save(R/'metrics/gradient_probe.json',r)
