import sys,json,hashlib,subprocess,torch
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'))
from diagnose import load,records,tensor,sha,encode,save
from codec_temporal import decode

def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def instrument(m):
    trace={'main':[],'hyper':[]};gc=m.gc.decompress;eb=m.eb.decompress;gcc=m.gc.compress;ebc=m.eb.compress;expected={}
    def main(strings,indexes,dtype=torch.float,means=None):
        y=gc(strings,indexes,dtype=dtype,means=means);q=m.gc.quantize(y,'symbols',means)
        if 'main' in expected:assert digest(q)==expected['main']
        trace['main'].append(dict(symbols=digest(q),indexes=digest(indexes),cdf=digest(m.gc._quantized_cdf)));return y
    def hyper(strings,shape,**kwargs):
        z=eb(strings,shape,**kwargs);q=m.eb.quantize(z,'symbols',m.eb._get_medians())
        if 'hyper' in expected:assert digest(q)==expected['hyper']
        trace['hyper'].append(dict(symbols=digest(q),cdf=digest(m.eb._quantized_cdf)));return z
    def main_compress(inputs,indexes,means=None):
        expected['main']=digest(m.gc.quantize(inputs,'symbols',means));return gcc(inputs,indexes,means=means)
    def hyper_compress(inputs):
        expected['hyper']=digest(m.eb.quantize(inputs,'symbols',m.eb._get_medians()));return ebc(inputs)
    m.gc.compress=main_compress;m.eb.compress=hyper_compress;m.gc.decompress=main;m.eb.decompress=hyper;return trace
torch.set_num_threads(4)
if len(sys.argv)>1 and sys.argv[1]=='child':
    m,c=load(sys.argv[2]);trace=instrument(m)
    for stream in json.loads(Path(sys.argv[3]).read_text()):decode(stream,m,sha(sys.argv[2]))
    save(sys.argv[4],trace)
else:
    dest=R/'metrics/symbol_audit.json';previous=json.loads(dest.read_text()) if dest.exists() else [];rows=[r for r in previous if r.get('videos')==18];done={r['model'] for r in rows}
    for ck in sorted((R/'artifacts').glob('*/model.pt')):
        if ck.parent.name.startswith('smoke') or ck.parent.name in done:continue
        m,c=load(ck);trace=instrument(m);jobs=[]
        for i,r in enumerate(records()[1]):
            stream=ck.parent/f'audit_{i:02d}.bin';encode(stream,m,tensor(r),sha(ck));original=ck.parent/f'dev{i:02d}/sequence.bin';assert sha(stream)==sha(original);jobs.append(str(stream))
        trace['hyper']=trace['hyper'][1::2];jobfile=ck.parent/'audit_jobs.json';save(jobfile,jobs);save(ck.parent/'audit_encoder.json',trace);child=ck.parent/'audit_child.json';subprocess.run([sys.executable,__file__,'child',str(ck),str(jobfile),str(child)],check=True);other=json.loads(child.read_text());assert trace==other,ck;rows.append(dict(model=ck.parent.name,main_hyper_symbols_exact=True,cdf_indexes_tables_exact=True,stream_identical_to_evaluation=True,videos=18,slices=len(trace['main'])));save(dest,rows);print(ck.parent.name,'PASS',flush=True)
