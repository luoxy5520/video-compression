import sys,time,json,subprocess,os
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];os.environ['TORCH_HOME']=str(R/'artifacts/perceptual_weights');sys.path.insert(0,str(R/'scripts'))
from resume_test_worker import model,pack,quality
from diagnose import save,tensor
while not all((R/f'metrics/independent_worker{i}.json').exists() for i in (0,1)):time.sleep(20)
from pixels import vae,rgb,decode as vae_decode
import lpips
from DISTS_pytorch import DISTS
v=vae();lp=lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False);di=DISTS().cuda().eval().requires_grad_(False);data=sum([json.loads((R/f'metrics/heldout_lane{i}.json').read_text()) for i in (0,1)],[]);data=[r for r in data if r['role']=='long_sequence_test'];assert len(data)==4
cases=[]
for name in ('R3_long','M4_long','M5','H5'):
    cases.append(dict(model=name,family='modern',point=1.,checkpoint=str(R/f'artifacts/resume/{name}/model.pt')))
refs={};rows=[];out=R/'artifacts/resume/long_test';out.mkdir(exist_ok=True)
with torch.no_grad():
    for case in cases:
        folder=out/case['model'];folder.mkdir(exist_ok=True);save(folder/'case.json',case);m=model(case);prepared=[];jobs=[]
        try:
            for r in data:
                leaf=folder/f'sample{r["index"]}';leaf.mkdir(exist_ok=True);stats,rec=pack(case,m,tensor(r),leaf/'sequence.bin');save(leaf/'encoder_trace.json',stats.pop('trace'));torch.save(rec,leaf/'encoder.pt');prepared.append((r,leaf,stats));jobs.append(dict(stream=str(leaf/'sequence.bin'),output=str(leaf/'decoded.pt'),trace=str(leaf/'decoder_trace.json')))
            save(folder/'jobs.json',jobs);subprocess.run([sys.executable,str(R/'scripts/resume_test_worker.py'),'decode',str(folder/'case.json'),str(folder/'jobs.json')],check=True)
            for r,leaf,stats in prepared:
                rec=torch.load(leaf/'decoded.pt',weights_only=True);assert torch.equal(rec,torch.load(leaf/'encoder.pt',weights_only=True));assert json.loads((leaf/'encoder_trace.json').read_text())==json.loads((leaf/'decoder_trace.json').read_text())
                if r['index'] not in refs:refs[r['index']]=rgb(vae_decode(v,tensor(r)))
                image=rgb(vae_decode(v,rec));q=quality(refs[r['index']],image,lp,di);_,_,info=m(tensor(r));state=info['state'];st=[dict(name=k,shape=list(t.shape),bytes=t.numel()*t.element_size(),norm=t.norm().item(),finite=bool(torch.isfinite(t).all())) for k,t in state.items() if torch.is_tensor(t)];rows.append(dict(model=case['model'],video=r['index'],latent_t=len(rec),frames=r['frames'],**stats,**q,latent_mse=(rec-tensor(r)).square().mean().item(),state=st,independent_process=True,trace_equal=True,status='complete'));save(R/'metrics/long_sequence_rows.json',rows)
        except Exception as e:
            rows.append(dict(model=case['model'],status='failed',error=repr(e)));save(R/'metrics/long_sequence_rows.json',rows)
        print('LONG_TEST',case['model'],flush=True)
save(R/'metrics/resume_long_test.json',dict(state='complete_available_measurements',failures=sum(r['status']=='failed' for r in rows),videos=4,sequences_per_length=2));print('LONG_TEST_COMPLETE',flush=True)
