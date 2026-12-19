import sys,time,json,subprocess
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,sha
from diagnose import tensor,records,save

def run():
    ck=R/'artifacts/resume/M4_long/model.pt'
    while not (ck.parent/'evaluation.json').exists():time.sleep(10)
    m,c=load(ck);out=R/'artifacts/resume/memory_interventions';out.mkdir(exist_ok=True);jobs=[];expected={};rows=[]
    for intervention in ('normal','zero','history_shuffle','spatial_shuffle','stale','reset_2','reset_3'):
        for i,r in enumerate(records()[1]):
            leaf=out/f'{intervention}_{i:02d}';leaf.mkdir(exist_ok=True);stats,rec=encode(leaf/'sequence.bin',m,tensor(r),sha(ck),intervention);save(leaf/'encoder_trace.json',stats.pop('trace'));torch.save(rec,leaf/'encoder.pt');jobs.append(dict(stream=str(leaf/'sequence.bin'),output=str(leaf/'decoded.pt'),trace=str(leaf/'decoder_trace.json')));expected[str(leaf)]=(stats,r,intervention)
    save(out/'jobs.json',jobs);subprocess.run([sys.executable,str(R/'scripts/resume_eval.py'),'decode',str(ck),str(out/'jobs.json')],check=True)
    for leaf,(stats,r,intervention) in expected.items():
        leaf=Path(leaf);a=json.loads((leaf/'encoder_trace.json').read_text());b=json.loads((leaf/'decoder_trace.json').read_text());assert a==b;rec=torch.load(leaf/'decoded.pt',weights_only=True);assert torch.equal(rec,torch.load(leaf/'encoder.pt',weights_only=True));base=Path(c['config']['base']).parent/f'dev{int(leaf.name.split("_")[-1]):02d}/decoded.pt';assert torch.equal(rec,torch.load(base,weights_only=True));rows.append(dict(intervention=intervention,video=r['path'],**stats,latent_mse=(rec-tensor(r)).square().mean().item(),independent_process=True,reconstruction_unchanged=True,symbols_cdf_memory_exact=True))
    save(R/'metrics/memory_interventions.json',rows);print('MEMORY_INTERVENTIONS_PASS',len(rows),flush=True)
if __name__=='__main__':torch.set_num_threads(4);run()
