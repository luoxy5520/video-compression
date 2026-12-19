import sys,json,time,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'))
from diagnose import save
for marker in ('resume_mechanism_lane0','resume_mechanism_lane1','resume_matched'):
    p=R/f'metrics/{marker}.json'
    while not p.exists():time.sleep(10)
    assert json.loads(p.read_text())['state']=='complete',p
candidates=[]
for name in ('R3_B','R4_B','R5_B','U3','U4','M5','H5','R3_long'):
    p=R/f'artifacts/resume/{name}/evaluation.json';rr=json.loads(p.read_text());assert len(rr)==18;score=sum(8*r['actual_bytes']/499200+16*r['latent_mse'] for r in rr)/18;candidates.append(dict(model=name,score=score,checkpoint=str(p.parent/'model.pt')))
selected=min(candidates,key=lambda x:x['score']);source=selected['checkpoint'];save(R/'metrics/vae_source_selection.json',dict(candidates=candidates,selected=selected,criterion='predeclared actual bits per source latent element + 16*latent MSE, global development mean; no per-video selection'))
for mode in ('F1','F2','F3'):
    cmd=[sys.executable,str(R/'scripts/resume_pixel_train.py'),'--mode',mode,'--source',source,'--steps','50']
    with (R/f'logs/resume/{mode}.log').open('a') as f:
        f.write(json.dumps(dict(command=cmd,time=time.time()))+'\n');f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True);subprocess.run([sys.executable,str(R/'scripts/resume_eval.py'),str(R/f'artifacts/resume/{mode}/model.pt')],stdout=f,stderr=subprocess.STDOUT,check=True)
# Equal short-screen budgets, then extend every surviving F branch to avoid choosing by unmeasured pixel quality.
for mode in ('F1','F2','F3'):
    cmd=[sys.executable,str(R/'scripts/resume_pixel_train.py'),'--mode',mode,'--source',source,'--steps','250']
    with (R/f'logs/resume/{mode}.log').open('a') as f:
        f.write(json.dumps(dict(command=cmd,time=time.time()))+'\n');f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True);subprocess.run([sys.executable,str(R/'scripts/resume_eval.py'),str(R/f'artifacts/resume/{mode}/model.pt')],stdout=f,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,str(R/'scripts/resume_pixels.py')],check=True);subprocess.run([sys.executable,str(R/'scripts/resume_status.py')],check=True)
# Freeze selection before any independent-test latent is generated/read.
choices=[dict(model=selected['model'],checkpoint=source)]
for mode in ('F1','F2','F3'):choices.append(dict(model=mode,checkpoint=str(R/f'artifacts/resume/{mode}/model.pt')))
for item in choices:
    p=Path(item['checkpoint']).parent;rr=json.loads((p/'pixels.json').read_text());item['score']=sum(r['psnr_y']-4*__import__('math').log(r['actual_bytes']) for r in rr)/18
best=max(choices,key=lambda x:x['score']);save(R/'metrics/final_model_selection.json',dict(candidates=choices,selected=best,criterion='PSNR-Y - 4*ln(actual bytes), common development criterion fixed before independent test',test_protocol=dict(quant_steps=[.5,.75,1.,1.5,2.,3.],h264_qp=[18,24,30,36,42,48,51],fps=16,resolution=[832,480],frames=17,bootstrap_seed=20261203),frozen_unix=time.time()));save(R/'metrics/resume_training_complete.json',dict(state='complete',independent_test_not_yet_used=True))
