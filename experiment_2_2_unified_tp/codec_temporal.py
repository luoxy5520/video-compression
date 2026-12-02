"""Minimal unified intra/inter codec. Context is exclusively decoded, detached latent."""
import sys, json, struct, hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiment_2'))
from codec import Intra, sha
from compressai.entropy_models import EntropyBottleneck, GaussianConditional

class UnifiedTemporalCodec(nn.Module):
    def __init__(self, channels=32, ctx_channels=32, zero_context=False):
        super().__init__(); self.channels=channels; self.zero_context=zero_context
        self.ctx_net=nn.Sequential(nn.Conv2d(16,ctx_channels,3,padding=1),nn.GELU())
        self.intra_in=nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.GELU())
        self.inter_in=nn.Sequential(nn.Conv2d(16+ctx_channels,32,3,padding=1),nn.GELU())
        self.ga_shared=nn.Conv2d(32,channels,3,2,1)
        self.ctx_prior=nn.Conv2d(ctx_channels,channels,3,2,1)
        self.ha=nn.Sequential(nn.Conv2d(channels,channels,3,2,1),nn.GELU(),nn.Conv2d(channels,channels,3,2,1))
        self.hs=nn.Sequential(nn.ConvTranspose2d(channels,channels,4,2,1),nn.GELU(),nn.ConvTranspose2d(channels,channels,4,2,1))
        self.prior_fusion=nn.Sequential(nn.Conv2d(2*channels,2*channels,1),nn.GELU(),nn.Conv2d(2*channels,2*channels,3,padding=1))
        self.gs_intra_in=nn.Conv2d(channels,channels,3,padding=1)
        self.gs_inter_in=nn.Conv2d(2*channels,channels,3,padding=1)
        self.gs_shared=nn.Sequential(nn.ConvTranspose2d(channels,32,4,2,1),nn.GELU(),nn.Conv2d(32,16,3,padding=1))
        self.eb=EntropyBottleneck(channels); self.gc=GaussianConditional(None)
    def context(self,previous,hw):
        if previous is None:return None,None
        ctx=self.ctx_net(previous.detach())
        if self.zero_context:ctx=torch.zeros_like(ctx)
        return ctx,self.ctx_prior(ctx)
    def prior(self,z,cp,hw):
        h=self.hs(z)[...,:hw[0],:hw[1]]
        if cp is None:cp=torch.zeros_like(h)
        means,raw=self.prior_fusion(torch.cat([h,cp],1)).chunk(2,1)
        return means,F.softplus(raw)+.11
    def synthesis(self,y,cp,hw):
        h=self.gs_intra_in(y) if cp is None else self.gs_inter_in(torch.cat([y,cp],1))
        return self.gs_shared(h)[...,:hw[0],:hw[1]]
    def forward_frame(self,x,previous):
        ctx,cp=self.context(previous,x.shape[-2:]); h=self.intra_in(x) if ctx is None else self.inter_in(torch.cat([x,ctx],1)); y=self.ga_shared(h); z=self.ha(y)
        # Hard reconstructed values with STE: training history is decoder-reconstructable.
        med=self.eb._get_medians(); zq=(z-med).round()+med; zh=z+(zq-z).detach() if self.training else zq
        _,pz=self.eb(zh,training=False); means,scales=self.prior(zh,cp,y.shape[-2:])
        yq=(y-means).round()+means; yh=y+(yq-y).detach() if self.training else yq; _,py=self.gc(yh,scales,means=means,training=False)
        return self.synthesis(yh,cp,x.shape[-2:]),sum(-p.clamp_min(1e-9).log2().sum() for p in (py,pz))
    def forward(self,x):
        out=[]; bits=0; previous=None
        for f in x.split(1):
            rec,b=self.forward_frame(f,previous);out.append(rec);bits=bits+b;previous=rec.detach()
        return torch.cat(out),bits/x.numel()
    def update(self):
        self.eb.update(force=True);self.gc.update_scale_table(torch.exp(torch.linspace(-2.2,5.5,64)),force=True)
    @torch.no_grad()
    def compress(self,x,previous):
        ctx,cp=self.context(previous,x.shape[-2:]);y=self.ga_shared(self.intra_in(x) if ctx is None else self.inter_in(torch.cat([x,ctx],1)));z=self.ha(y)
        zs=self.eb.compress(z);zh=self.eb.decompress(zs,z.shape[-2:]);means,scales=self.prior(zh,cp,y.shape[-2:]);ys=self.gc.compress(y,self.gc.build_indexes(scales),means=means)
        return [ys[0],zs[0]],[list(y.shape[-2:]),list(z.shape[-2:])]
    @torch.no_grad()
    def decompress(self,strings,shapes,hw,previous):
        _,cp=self.context(previous,hw);z=self.eb.decompress([strings[1]],shapes[1]);means,scales=self.prior(z,cp,shapes[0]);y=self.gc.decompress([strings[0]],self.gc.build_indexes(scales),means=means)
        return self.synthesis(y,cp,hw)

def make(group):return Intra('I3') if group=='G0' else UnifiedTemporalCodec(zero_context=group=='G1')
def load(path):
    c=torch.load(path,map_location='cpu',weights_only=True);m=make(c['group'])
    for n,b in m.named_buffers():
        if n in c['state']:b.resize_(c['state'][n].shape)
    m.load_state_dict(c['state']);return m.eval(),c

@torch.no_grad()
def encode(path,m,x,model_id):
    frames=[];payload=[];previous=None
    for f in x.split(1):
        strings,shapes=m.compress(f) if isinstance(m,Intra) else m.compress(f,previous)
        previous=m.decompress(strings,shapes,x.shape[-2:]) if isinstance(m,Intra) else m.decompress(strings,shapes,x.shape[-2:],previous)
        frames.append(dict(shapes=shapes,lengths=list(map(len,strings))));payload.extend(strings)
    p=b''.join(payload);header=json.dumps(dict(version=1,model_id=model_id,hw=list(x.shape[-2:]),frames=frames,checksum=hashlib.sha256(p).hexdigest()),sort_keys=True,separators=(',',':')).encode();blob=b'UTP1'+struct.pack('<I',len(header))+header+p;Path(path).write_bytes(blob)
    main=sum(f['lengths'][0] for f in frames);hyper=sum(f['lengths'][1] for f in frames);metadata=8+len(header)
    assert main+hyper+metadata==len(blob)
    return dict(actual_bytes=len(blob),main_bytes=main,hyper_bytes=hyper,metadata_bytes=metadata,slices=[dict(t=t,main_bytes=f['lengths'][0],hyper_bytes=f['lengths'][1]) for t,f in enumerate(frames)],stream_sha256=sha(path))
@torch.no_grad()
def decode(path,m,model_id):
    b=Path(path).read_bytes();assert b[:4]==b'UTP1';n=struct.unpack('<I',b[4:8])[0];h=json.loads(b[8:8+n]);p=b[8+n:];assert h['version']==1 and h['model_id']==model_id and hashlib.sha256(p).hexdigest()==h['checksum'];off=0;out=[];previous=None
    for f in h['frames']:
        strings=[]
        for size in f['lengths']:assert size>0 and off+size<=len(p);strings.append(p[off:off+size]);off+=size
        previous=m.decompress(strings,f['shapes'],h['hw']) if isinstance(m,Intra) else m.decompress(strings,f['shapes'],h['hw'],previous);out.append(previous)
    assert off==len(p);return torch.cat(out)
if __name__=='__main__':
    torch.set_num_threads(4);m,_=load(sys.argv[1]);torch.save(decode(sys.argv[2],m,sha(sys.argv[1])),sys.argv[3])
