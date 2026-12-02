"""Mechanism checks complement actual bitstream gates; no dataset access."""
import torch
from codec_temporal import UnifiedTemporalCodec
from train_temporal import R
from common import save

def main():
    torch.set_num_threads(4);torch.manual_seed(20261202)
    zero=UnifiedTemporalCodec(zero_context=True).eval();real=UnifiedTemporalCodec().eval();real.load_state_dict(zero.state_dict())
    x=torch.randn(1,16,12,16);a=torch.randn_like(x);b=torch.randn_like(x)
    with torch.no_grad():
        za,zp=zero.context(a,x.shape[-2:]);zb,zq=zero.context(b,x.shape[-2:]);assert torch.equal(za,zb) and torch.equal(zp,zq) and torch.count_nonzero(za)==0
        ra,rp=real.context(a,x.shape[-2:]);rb,rq=real.context(b,x.shape[-2:]);assert not torch.equal(ra,rb) and not torch.equal(rp,rq)
        zero_a,_=zero.forward_frame(x,a);zero_b,_=zero.forward_frame(x,b);assert torch.equal(zero_a,zero_b)
        real_a,_=real.forward_frame(x,a);real_b,_=real.forward_frame(x,b);assert not torch.equal(real_a,real_b)
    a.requires_grad_();ctx,cp=real.context(a,x.shape[-2:]);cp.sum().backward();assert a.grad is None
    assert sum(p.numel() for p in zero.parameters())==sum(p.numel() for p in real.parameters())
    save(R/'results/control_checks.json',dict(zero_ctx_history_invariant=True,real_ctx_history_sensitive=True,context_detached=True,equal_parameters=True,parameters=sum(p.numel() for p in real.parameters())))
if __name__=='__main__':main()
