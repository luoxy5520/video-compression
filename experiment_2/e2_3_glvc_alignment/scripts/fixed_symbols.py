"""Fixed integer-symbol probability experiment; simple fitted priors are adaptation controls, not GLVC memory."""
import sys,json,struct,hashlib,subprocess
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'))
from diagnose import load,records,tensor,save,sha,atomic_torch
from compressai.entropy_models import GaussianConditional

def gc():
    g=GaussianConditional(None);g.update_scale_table(torch.exp(torch.linspace(-2.2,5.5,64)),force=True);return g

def params(c,prev,mem,hyper,shape):
    mode=c['mode'];base=c['sigma'].view(1,-1,1,1)
    if prev is None or mode=='none':return torch.zeros(shape),base.expand(shape)
    state=prev if mode in ('previous','hyper_previous') else mem
    mu=(c['slope'].view(1,-1,1,1)*state+c['bias'].view(1,-1,1,1)).round()
    scale=c['residual_sigma'].view(1,-1,1,1).expand(shape)
    if mode=='hyper_previous':scale=(hyper*c['hyper_ratio'].view(1,-1,1,1)).clamp_min(.11)
    return mu,scale

def decode(model,stream,out):
    c=torch.load(model,weights_only=True);m,_=load(c['encoder']);g=gc();blob=Path(stream).read_bytes();n=struct.unpack('<I',blob[4:8])[0];h=json.loads(blob[8:8+n]);assert h['model']==sha(model);payload=blob[8+n:];assert hashlib.sha256(payload).hexdigest()==h['checksum'];offset=0;prev=mem=None;ys=[]
    for frame in h['frames']:
        ny,nz=frame['lengths'];bs=payload[offset:offset+ny];zs=payload[offset+ny:offset+ny+nz];offset+=ny+nz;hyper=None
        if nz:
            z=m.eb.decompress([zs],frame['zshape']);hyper=m.hs(z)[...,:frame['shape'][-2],:frame['shape'][-1]]+.11
        mu,scale=params(c,prev,mem,hyper,frame['shape']);y=g.decompress([bs],g.build_indexes(scale),means=mu);ys.append(y);prev=y;mem=y if mem is None else .5*mem+.5*y
    assert offset==len(payload);torch.save(torch.cat(ys),out)

@torch.no_grad()
def run(only=None):
    torch.set_num_threads(4);out=R/'artifacts/fixed_symbols';out.mkdir(exist_ok=True);encoder=R/'artifacts/A0_random_l16/model.pt';m,_=load(encoder);train=[]
    for r in records()[0]:
        x=tensor(r);y=m.ga(x).round();z=m.ha(y);zs=m.eb.compress(z);zh=m.eb.decompress(zs,z.shape[-2:]);hyper=m.hs(zh)[...,:y.shape[-2],:y.shape[-1]]+.11;train.append((y,hyper))
    all_y=torch.cat([y for y,h in train]);sigma=all_y.square().mean((0,2,3)).sqrt().clamp_min(.11);metrics=R/'metrics/fixed_symbols.json';rows=[r for r in json.loads(metrics.read_text()) if r['mode']!=only] if only and metrics.exists() else []
    for mode in ('none','previous','recurrent','hyper_previous'):
        if only and mode!=only:continue
        xx=[];yy=[];hh=[]
        for y,h in train:
            mem=y[:1]
            for t in range(1,5):
                xx.append(y[t-1:t] if mode!='recurrent' else mem);yy.append(y[t:t+1]);hh.append(h[t:t+1]);mem=.5*mem+.5*y[t:t+1]
        a=torch.cat(xx);b=torch.cat(yy);hv=torch.cat(hh);dims=(0,2,3);am=a.mean(dims);bm=b.mean(dims);slope=((a-am[None,:,None,None])*(b-bm[None,:,None,None])).mean(dims)/a.var(dims,unbiased=False).clamp_min(1e-6);bias=bm-slope*am;res=b-(slope[None,:,None,None]*a+bias[None,:,None,None]).round();rs=res.square().mean(dims).sqrt().clamp_min(.11);ratio=(res/hv).square().mean(dims).sqrt().clamp_min(.01);c=dict(mode=mode,encoder=str(encoder),sigma=sigma,slope=slope,bias=bias,residual_sigma=rs,hyper_ratio=ratio);model=out/f'{mode}.pt';atomic_torch(model,c);g=gc()
        for i,r in enumerate(records()[1]):
            x=tensor(r);symbols=m.ga(x).round();payload=[];frames=[];prev=mem=None;estimated=0
            for y in symbols.split(1):
                hyper=None;zs=b'';zshape=None
                if mode=='hyper_previous':
                    z=m.ha(y);zshape=list(z.shape[-2:]);zs=m.eb.compress(z)[0];zh=m.eb.decompress([zs],zshape);hyper=m.hs(zh)[...,:y.shape[-2],:y.shape[-1]]+.11
                mu,scale=params(c,prev,mem,hyper,list(y.shape));bs=g.compress(y,g.build_indexes(scale),means=mu)[0];estimated+=-g._likelihood(y,scale,means=mu).clamp_min(1e-9).log2().sum().item();payload.extend([bs,zs]);frames.append(dict(lengths=[len(bs),len(zs)],shape=list(y.shape),zshape=zshape));prev=y;mem=y if mem is None else .5*mem+.5*y
            p=b''.join(payload);h=json.dumps(dict(model=sha(model),frames=frames,checksum=hashlib.sha256(p).hexdigest()),sort_keys=True,separators=(',',':')).encode();blob=b'FSY1'+struct.pack('<I',len(h))+h+p;stream=out/f'{mode}_{i:02d}.bin';stream.write_bytes(blob);dest=out/f'{mode}_{i:02d}.decoded.pt';subprocess.run([sys.executable,__file__,'decode',str(model),str(stream),str(dest)],check=True);assert torch.equal(symbols,torch.load(dest,weights_only=True));rows.append(dict(mode=mode,video=r['path'],main_bytes=sum(f['lengths'][0] for f in frames),hyper_bytes=sum(f['lengths'][1] for f in frames),metadata_bytes=8+len(h),total_bytes=len(blob),estimated_main_bits=estimated,symbols_equal=True,independent_process=True));save(R/'metrics/fixed_symbols.json',rows)
if __name__=='__main__':
    torch.set_num_threads(4)
    if len(sys.argv)>1 and sys.argv[1]=='decode':decode(*sys.argv[2:])
    else:run(sys.argv[2] if len(sys.argv)>2 and sys.argv[1]=='--mode' else None)
