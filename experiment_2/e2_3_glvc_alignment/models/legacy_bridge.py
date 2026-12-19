"""Reuse validated historical codec APIs; no historical source files modified."""
import sys,importlib.util,json
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));sys.path.insert(0,str(R.parent/'training_diagnosis/scripts'))
from diagnose import restore_state,sha
from resume_codec import digest
from codec_temporal import UnifiedTemporalCodec,encode as old_encode,decode as old_decode
from temporal_entropy_model import load_temporal,Temporal
spec=importlib.util.spec_from_file_location('uniform_codec',R.parent.parent/'codec/lvc.py');uniform=importlib.util.module_from_spec(spec);spec.loader.exec_module(uniform)
class QG2(UnifiedTemporalCodec):
    def __init__(self,q):super().__init__();self.q=q
    @torch.no_grad()
    def compress(self,x,previous):
        ctx,cp=self.context(previous,x.shape[-2:]);y=self.ga_shared(self.intra_in(x) if ctx is None else self.inter_in(torch.cat([x,ctx],1)));z=self.ha(y);zs=self.eb.compress(z);zh=self.eb.decompress(zs,z.shape[-2:]);mu,sc=self.prior(zh,cp,y.shape[-2:]);ys=self.gc.compress(y/self.q,self.gc.build_indexes(sc/self.q),means=mu/self.q);return [ys[0],zs[0]],[list(y.shape[-2:]),list(z.shape[-2:])]
    @torch.no_grad()
    def decompress(self,strings,shapes,hw,previous):
        _,cp=self.context(previous,hw);z=self.eb.decompress([strings[1]],shapes[1]);mu,sc=self.prior(z,cp,shapes[0]);y=self.gc.decompress([strings[0]],self.gc.build_indexes(sc/self.q),means=mu/self.q)*self.q;return self.synthesis(y,cp,hw)
def load(case):
    if case['family']=='uniform':return None
    if case['family']=='tp2':return load_temporal(case['checkpoint'])[0]
    c=torch.load(case['checkpoint'],weights_only=True,map_location='cpu');m=QG2(case['point']);restore_state(m,c['state']);return m.eval()
def instrument(m,family):
    g=m.base.gc if family=='tp2' else m.gc;e=m.base.eb if family=='tp2' else m.eb;original=getattr(m,'_audit_originals',None)
    if original is None:original=(g.decompress,e.decompress);m._audit_originals=original
    gd,ed=original;tr={'main':[],'hyper':[]}
    def main(strings,indexes,dtype=torch.float,means=None):
        y=gd(strings,indexes,dtype=dtype,means=means);tr['main'].append(dict(symbols=digest(g.quantize(y,'symbols',means)),indexes=digest(indexes),cdf=digest(g._quantized_cdf)));return y
    def hyper(strings,shape,**kw):
        z=ed(strings,shape,**kw);tr['hyper'].append(dict(symbols=digest(e.quantize(z,'symbols',e._get_medians())),cdf=digest(e._quantized_cdf)));return z
    g.decompress=main;e.decompress=hyper;return tr
@torch.no_grad()
def encode(case,m,x,path):
    family=case['family']
    if family=='uniform':
        a=x.permute(1,0,2,3)[None].numpy();st=uniform.encode(a,path,dict(bits=case['point'],granularity='channel',percentile=100),dict(algorithm='zstd',shuffle=False),dict(fps=16,width=832,height=480,frames=4*(len(x)-1)+1));z=torch.from_numpy(uniform.decode(path)[0]).permute(1,0,2,3).contiguous();return dict(actual_bytes=st['total_bytes'],main_bytes=st['payload_bytes'],hyper_bytes=0,metadata_bytes=st['header_bytes'],trace=None),z
    tr=instrument(m,family)
    if family=='tp2':
        st=m.compress_video(x,path,sha(case['checkpoint']));q,z=m.decompress_video(path,sha(case['checkpoint']));# internal verification appends decode traces; retain encoder half
        tr['main']=tr['main'][:len(x)];tr['hyper']=tr['hyper'][:len(x)];main=sum(v['main'] for v in st['slices']);hyper=sum(v['hyper'] for v in st['slices'])
    else:
        st=old_encode(path,m,x,sha(case['checkpoint']));z=old_decode(path,m,sha(case['checkpoint']));tr['main']=tr['main'][:len(x)];tr['hyper']=tr['hyper'][:2*len(x)][1::2];main=st['main_bytes'];hyper=st['hyper_bytes']
    return dict(actual_bytes=st['actual_bytes'],main_bytes=main,hyper_bytes=hyper,metadata_bytes=st['metadata_bytes'],trace=tr),z
@torch.no_grad()
def decode(case,m,path):
    family=case['family']
    if family=='uniform':return torch.from_numpy(uniform.decode(path)[0]).permute(1,0,2,3).contiguous(),None
    tr=instrument(m,family)
    if family=='tp2':q,z=m.decompress_video(path,sha(case['checkpoint']))
    else:z=old_decode(path,m,sha(case['checkpoint']))
    return z,tr
