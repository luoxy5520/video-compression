"""Causal Wan-latent codec adaptation. DC widths/update operators are our adaptation, not unpublished GLVC settings."""
import sys,json,struct,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from diagnose import Intra,load as load_base,restore_state,sha
from compressai.entropy_models import EntropyBottleneck

def ste(x):return x+(x.round()-x).detach() if torch.is_grad_enabled() else x.round()
def digest(t):
    t=t.detach().cpu().contiguous()
    if t.is_floating_point():t=t+0.0 # canonical IEEE signed zero, no numeric tolerance
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()
class DC(nn.Module):
    def __init__(self,c):
        super().__init__();self.dw=nn.Conv2d(c,c,3,padding=1,groups=c);self.pw=nn.Conv2d(c,2*c,1);self.out=nn.Conv2d(2*c,c,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x):return x+self.out(F.gelu(self.pw(self.dw(x))))
class Codec(nn.Module):
    def __init__(self,c,initialize=False):
        super().__init__();self.audit=True;self.c=c;self.base=load_base(c['base'])[0] if initialize else Intra('I3');self.enc_dc=DC(32);self.dec_dc=DC(32)
        self.enc_switch=nn.ModuleList([nn.Conv2d(32,32,1) for _ in range(2)]);self.dec_switch=nn.ModuleList([nn.Conv2d(32,32,1) for _ in range(2)])
        self.enc_cond=nn.Conv2d(32,32,1);self.dec_cond=nn.Conv2d(32,32,1)
        for m in list(self.enc_switch)+list(self.dec_switch)+[self.enc_cond,self.dec_cond]:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        self.adapt_first=nn.Conv2d(32,32,1);nn.init.eye_(self.adapt_first.weight[:,:,0,0]);nn.init.zeros_(self.adapt_first.bias)
        self.adapt=nn.Sequential(nn.Conv2d(64,32,1),nn.GELU(),DC(32),nn.Conv2d(32,32,1));nn.init.zeros_(self.adapt[-1].weight);nn.init.zeros_(self.adapt[-1].bias)
        self.context=DC(32);self.net=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.GELU(),DC(32),nn.Conv2d(32,64,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.spatial=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.GELU(),nn.Conv2d(32,64,1));nn.init.zeros_(self.spatial[-1].weight);nn.init.zeros_(self.spatial[-1].bias)
        self.global_mu=nn.Parameter(torch.zeros(1,32,1,1));self.global_logscale=nn.Parameter(torch.zeros(1,32,1,1));self.slope=nn.Parameter(torch.ones(1,32,1,1));self.bias=nn.Parameter(torch.zeros(1,32,1,1));self.res_logscale=nn.Parameter(torch.zeros(1,32,1,1));self.hyper_gain=nn.Parameter(torch.zeros(1,32,1,1))
        self.small_ha=nn.Sequential(nn.Conv2d(32,8,3,2,1),nn.GELU(),nn.Conv2d(8,8,3,2,1));self.small_hs=nn.Sequential(nn.ConvTranspose2d(8,32,4,2,1),nn.GELU(),nn.ConvTranspose2d(32,32,4,2,1),nn.Softplus());self.small_eb=EntropyBottleneck(8)
    def ctx(self,state,like,intervene='normal'):
        if not state or self.c['history']=='none' or intervene=='zero':return torch.zeros_like(like)
        f=state['feature'];h=self.c['history']
        if h=='previous':v=f
        elif h=='two':v=f+self.adapt(torch.cat([state.get('older',torch.zeros_like(f)),f],1))
        elif h=='ema':v=state['ema']
        elif h=='memory':v=state['memory']
        else:raise ValueError(h)
        if intervene=='stale':v=state.get('first',v)
        if intervene=='spatial_shuffle':v=torch.flip(v,[-1,-2])
        if intervene=='history_shuffle':
            bank=state.get('bank',[v]);v=bank[12345%len(bank)] # deterministic controlled spatial intervention, both ends
        return self.context(v) if self.c.get('neural',True) else v
    def update_state(self,state,feature,intervene='normal'):
        old=state.get('memory') if state else None
        memory=(self.adapt_first(feature) if old is None else feature+self.adapt(torch.cat([old,feature],1))) if self.c['history']=='memory' else feature
        result=dict(feature=feature,memory=memory,first=state['first'] if state else (memory if self.c['history']=='memory' else feature))
        if intervene=='history_shuffle':result['bank']=(state.get('bank',[]) if state else [])+[memory]
        if self.c['history']=='two':result['older']=state['feature'] if state else torch.zeros_like(feature)
        if self.c['history']=='ema':result['ema']=feature if not state else .5*state['ema']+.5*feature
        return result
    def analysis(self,x,ctx,t):
        y=self.base.ga(x)
        if self.c.get('conditional'):y=y+self.enc_cond(ctx)
        if self.c.get('switch'):y=y+self.enc_switch[int(t>0)](y)
        return (self.enc_dc(y) if self.c.get('dc') else y)/self.c.get('quant_step',1.0)
    def synthesis(self,y,ctx,t,hw):
        y=y*self.c.get('quant_step',1.0)
        f=self.dec_dc(y) if self.c.get('dc') else y
        if self.c.get('switch'):f=f+self.dec_switch[int(t>0)](f)
        if self.c.get('conditional'):f=f+self.dec_cond(ctx)
        return self.base.gs(f)[...,:hw[0],:hw[1]],f
    def hyper_modules(self):return (self.small_ha,self.small_hs,self.small_eb) if self.c.get('hyper')==8 else (self.base.ha,self.base.hs,self.base.eb)
    def prior(self,ctx,t,hyper,hw):
        if self.c.get('original'):return torch.zeros_like(ctx),hyper/self.c.get('quant_step',1.0)
        mu=self.global_mu.expand_as(ctx);log=self.global_logscale.expand_as(ctx)
        if t>0 and self.c['history']!='none':mu=self.slope*ctx+self.bias;log=self.res_logscale.expand_as(ctx)
        if self.c.get('neural',True):
            dm,ds=self.net(ctx).chunk(2,1);mu=mu+dm;log=log+ds.clamp(-4,4)
        if hyper is not None:log=log+torch.tanh(self.hyper_gain)*(hyper.clamp_min(.11).log()-log.detach())
        return ste(mu/self.c.get('quant_step',1.0)),log.clamp(-2.2,5.5).exp()/self.c.get('quant_step',1.0)
    def spatial_prior(self,anchors,mu,sc):
        dm,ds=self.spatial(anchors*self.c.get('quant_step',1.0)).chunk(2,1);return ste(mu+dm/self.c.get('quant_step',1.0)),sc*ds.clamp(-3,3).exp()
    @staticmethod
    def mask(y):
        h,w=y.shape[-2:];return ((torch.arange(h,device=y.device)[:,None]+torch.arange(w,device=y.device)[None,:])%2==0).view(1,1,h,w).expand_as(y)
    def forward(self,x,bptt=1,intervene='normal'):
        out=[];state=None;rates=[];syms=[];hs=[]
        for t,f in enumerate(x.split(1)):
            zero=f.new_zeros((1,32,(f.shape[-2]+1)//2,(f.shape[-1]+1)//2));ctx=self.ctx(state,zero,intervene);y=self.analysis(f,ctx,t);yhat=ste(y);hyper=None;bh=y.new_zeros(())
            if self.c.get('hyper'):
                ha,hd,eb=self.hyper_modules();z=ha((y if self.c.get('original') else yhat)*self.c.get('quant_step',1.0));med=eb._get_medians();zh=z+torch.empty_like(z).uniform_(-.5,.5) if self.training and getattr(self,'hyper_noise',False) else ste(z-med)+med;hyper=hd(zh)[...,:y.shape[-2],:y.shape[-1]]+.11;pz=eb._likelihood(zh.permute(1,0,2,3).reshape(eb.channels,1,-1))[0];bh=-pz.clamp_min(1e-9).log2().sum()
            mu,sc=self.prior(ctx,t,hyper,y.shape[-2:]);py=self.base.gc._likelihood(yhat,sc,means=mu)
            if self.c.get('spatial'):
                mask=self.mask(yhat);mu2,sc2=self.spatial_prior(yhat*mask,mu,sc);p2=self.base.gc._likelihood(yhat,sc2,means=mu2);py=torch.where(mask,py,p2)
            bm=-py.clamp_min(1e-9).log2().sum();rec,feat=self.synthesis(yhat,ctx,t,x.shape[-2:]);state=self.update_state(state,feat,intervene);out.append(rec);syms.append(yhat);rates.append(bm);hs.append(bh)
            if bptt and (t+1)%bptt==0:state={k:v.detach() for k,v in state.items()}
        return torch.cat(out),(sum(rates)+sum(hs))/x.numel(),dict(main_bits=torch.stack(rates),hyper_bits=torch.stack(hs),symbols=torch.cat(syms),state=state)
    def update(self):
        self.base.update()
        if self.c.get('hyper')==8:self.small_eb.update(force=True)
    @torch.no_grad()
    def compress_frame(self,x,state,t,intervene='normal'):
        ctx=self.ctx(state,x.new_zeros((1,32,(x.shape[-2]+1)//2,(x.shape[-1]+1)//2)),intervene);y=self.analysis(x,ctx,t).round();hyper=None;zs=b'';zshape=None;zhash=None
        if self.c.get('hyper'):
            ha,hd,eb=self.hyper_modules();z=ha((self.analysis(x,ctx,t) if self.c.get('original') else y)*self.c.get('quant_step',1.0));zshape=list(z.shape[-2:]);zs=eb.compress(z)[0];zh=eb.decompress([zs],zshape);assert (not self.audit) or torch.equal(eb.quantize(z,'symbols',eb._get_medians()),eb.quantize(zh,'symbols',eb._get_medians()));zhash=digest(eb.quantize(zh,'symbols',eb._get_medians())) if self.audit else None;hyper=hd(zh)[...,:y.shape[-2],:y.shape[-1]]+.11
        mu,sc=self.prior(ctx,t,hyper,y.shape[-2:]);g=self.base.gc;strings=[];indexes=[];estimated=0.
        if self.c.get('spatial'):
            mask=self.mask(y);i=g.build_indexes(sc);strings.append(g.compress(y[mask].view(1,1,-1),i[mask].view(1,1,-1),means=mu[mask].view(1,1,-1))[0]);indexes.append(digest(i[mask]) if self.audit else None);estimated+=-g._likelihood(y[mask],sc[mask],means=mu[mask]).clamp_min(1e-9).log2().sum().item();mu2,sc2=self.spatial_prior(y*mask,mu,sc);i2=g.build_indexes(sc2);strings.append(g.compress(y[~mask].view(1,1,-1),i2[~mask].view(1,1,-1),means=mu2[~mask].view(1,1,-1))[0]);indexes.append(digest(i2[~mask]) if self.audit else None);estimated+=-g._likelihood(y[~mask],sc2[~mask],means=mu2[~mask]).clamp_min(1e-9).log2().sum().item()
        else:
            i=g.build_indexes(sc);strings.append(g.compress(y,i,means=mu)[0]);indexes.append(digest(i) if self.audit else None);estimated=-g._likelihood(y,sc,means=mu).clamp_min(1e-9).log2().sum().item()
        strings.append(zs);meta=dict(shape=list(y.shape),zshape=zshape,lengths=list(map(len,strings)));rec,feat=self.synthesis(y,ctx,t,x.shape[-2:]);new=self.update_state(state,feat,intervene);trace=dict(symbols=digest(y.to(torch.int32)),hyper_symbols=zhash,indexes=indexes,cdf=digest(g._quantized_cdf),memory=digest(new['memory'])) if self.audit else None;return strings,meta,new,rec,trace,estimated
    @torch.no_grad()
    def decompress_frame(self,strings,meta,state,t,hw,intervene='normal'):
        like=next(self.parameters()).new_zeros(meta['shape']);ctx=self.ctx(state,like,intervene);hyper=None;zhash=None
        if self.c.get('hyper'):
            ha,hd,eb=self.hyper_modules();zh=eb.decompress([strings[-1]],meta['zshape']);zhash=digest(eb.quantize(zh,'symbols',eb._get_medians())) if self.audit else None;hyper=hd(zh)[...,:like.shape[-2],:like.shape[-1]]+.11
        mu,sc=self.prior(ctx,t,hyper,like.shape[-2:]);g=self.base.gc;indexes=[]
        if self.c.get('spatial'):
            mask=self.mask(like);i=g.build_indexes(sc);y=like.clone();y[mask]=g.decompress([strings[0]],i[mask].view(1,1,-1),means=mu[mask].view(1,1,-1)).flatten();indexes.append(digest(i[mask]) if self.audit else None);mu2,sc2=self.spatial_prior(y*mask,mu,sc);i2=g.build_indexes(sc2);y[~mask]=g.decompress([strings[1]],i2[~mask].view(1,1,-1),means=mu2[~mask].view(1,1,-1)).flatten();indexes.append(digest(i2[~mask]) if self.audit else None)
        else:i=g.build_indexes(sc);y=g.decompress([strings[0]],i,means=mu);indexes.append(digest(i) if self.audit else None)
        rec,feat=self.synthesis(y,ctx,t,hw);new=self.update_state(state,feat,intervene);trace=dict(symbols=digest(y.to(torch.int32)),hyper_symbols=zhash,indexes=indexes,cdf=digest(g._quantized_cdf),memory=digest(new['memory'])) if self.audit else None;return rec,new,trace

def load(path):
    c=torch.load(path,map_location='cpu',weights_only=True);m=Codec(c['config']);restore_state(m,c['state']);return m.eval(),c
@torch.no_grad()
def encode(path,m,x,model_id,intervene='normal'):
    state=None;frames=[];payload=[];traces=[];recs=[];estimated=0
    for t,f in enumerate(x.split(1)):
        if intervene.startswith('reset_') and t and t%int(intervene.split('_')[1])==0:state=None
        ss,meta,state,rec,trace,est=m.compress_frame(f,state,t,intervene);payload+=ss;frames.append(meta);traces.append(trace);recs.append(rec);estimated+=est
    body=b''.join(payload);header=dict(version=1,model=model_id,hw=list(x.shape[-2:]),frames=frames,intervene=intervene,checksum=hashlib.sha256(body).hexdigest())
    if next(m.parameters()).is_cuda:
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        header['compute_backend']=dict(device='cuda',sm=list(torch.cuda.get_device_capability()),torch_version=str(torch.__version__),tf32=False)
    h=json.dumps(header,sort_keys=True,separators=(',',':')).encode();blob=b'RVC1'+struct.pack('<I',len(h))+h+body;Path(path).write_bytes(blob);main=sum(sum(f['lengths'][:-1]) for f in frames);hyper=sum(f['lengths'][-1] for f in frames);assert main+hyper+8+len(h)==len(blob)
    return dict(actual_bytes=len(blob),main_bytes=main,hyper_bytes=hyper,metadata_bytes=8+len(h),estimated_main_bits=estimated,slices=[dict(main_bytes=sum(f['lengths'][:-1]),hyper_bytes=f['lengths'][-1]) for f in frames],trace=traces),torch.cat(recs)
@torch.no_grad()
def decode(path,m,model_id):
    b=Path(path).read_bytes();assert b[:4]==b'RVC1';n=struct.unpack('<I',b[4:8])[0];h=json.loads(b[8:8+n]);body=b[8+n:];assert h['model']==model_id and hashlib.sha256(body).hexdigest()==h['checksum'];backend=h.get('compute_backend',dict(device='cpu'));assert next(m.parameters()).device.type==backend['device'],'Probability backend mismatch; use declared decoder backend'
    if backend['device']=='cuda':assert list(torch.cuda.get_device_capability())==backend['sm'] and not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    off=0;state=None;out=[];trace=[]
    for t,f in enumerate(h['frames']):
        if h['intervene'].startswith('reset_') and t and t%int(h['intervene'].split('_')[1])==0:state=None
        ss=[]
        for size in f['lengths']:ss.append(body[off:off+size]);off+=size
        rec,state,tr=m.decompress_frame(ss,f,state,t,h['hw'],h['intervene']);out.append(rec);trace.append(tr)
    assert off==len(body);return torch.cat(out),trace
