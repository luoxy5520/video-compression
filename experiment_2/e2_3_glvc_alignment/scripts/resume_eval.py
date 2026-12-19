import sys,json,time,subprocess
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,decode,sha
from diagnose import records,tensor,save

def child(ck,jobs):
    m,c=load(ck)
    for job in json.loads(Path(jobs).read_text()):
        rec,trace=decode(job['stream'],m,sha(ck));torch.save(rec,job['output']);save(job['trace'],trace)
def evaluate(ck,limit=18):
    torch.set_num_threads(4);m,c=load(ck);out=Path(ck).parent;prepared=[];jobs=[];rows=[]
    pixel_cache=out/'pixels.json'
    if pixel_cache.exists():
        prior=json.loads(pixel_cache.read_text())
        if prior and prior[0].get('checkpoint_sha256')!=sha(ck):pixel_cache.replace(out/('pixels_previous_'+prior[0].get('checkpoint_sha256','unknown')[:12]+'.json'))
    for i,r in enumerate(records()[1][:limit]):
        leaf=out/f'dev{i:02d}';leaf.mkdir(exist_ok=True);x=tensor(r);start=time.perf_counter();stats,rec=encode(leaf/'sequence.bin',m,x,sha(ck));enc_time=time.perf_counter()-start;torch.save(rec,leaf/'encoded_reconstruction.pt');save(leaf/'encoder_trace.json',stats['trace']);jobs.append(dict(stream=str(leaf/'sequence.bin'),output=str(leaf/'decoded.pt'),trace=str(leaf/'decoder_trace.json')));prepared.append((r,leaf,stats,enc_time))
    save(out/'decode_jobs.json',jobs);subprocess.run([sys.executable,__file__,'decode',str(ck),str(out/'decode_jobs.json')],check=True)
    basefolder=Path(c['config']['base']).parent
    for i,(r,leaf,st,enc_time) in enumerate(prepared):
        rec=torch.load(leaf/'decoded.pt',weights_only=True);expected=torch.load(leaf/'encoded_reconstruction.pt',weights_only=True);err=(rec-expected).abs().max().item();assert err<2e-6;trace=json.loads((leaf/'decoder_trace.json').read_text());assert st.pop('trace')==trace
        old=basefolder/f'dev{i:02d}/decoded.pt';same=torch.equal(rec,torch.load(old,weights_only=True)) if old.exists() else False
        if c['training']['stage']=='A' and not c['config'].get('conditional') and not c['config'].get('dc') and not c['config'].get('switch'):assert same,'Frozen codec reconstruction changed'
        rows.append(dict(model=out.name,video=r['path'],**st,latent_mse=(rec-tensor(r)).square().mean().item(),mse_per_slice=(rec-tensor(r)).square().mean((1,2,3)).tolist(),independent_process=True,symbols_cdf_memory_exact=True,float_max_error=err,reconstruction_equal_to_base=same,cpu_encode_seconds=enc_time,checkpoint_sha256=sha(ck)));save(out/'evaluation.json',rows)
    print(out.name,'EVALUATED',len(rows),sum(r['actual_bytes'] for r in rows)/len(rows),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='decode':child(*sys.argv[2:])
    else:evaluate(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 18)
