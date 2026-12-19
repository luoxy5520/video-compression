"""Equal 50-step loss screens, then extend one development-selected valid F candidate to 250 steps."""
import sys,json,time,subprocess,math,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));from diagnose import save

def wait_for_existing_f_worker():
    while True:
        active=False
        for p in Path('/proc').iterdir():
            if not p.name.isdigit() or int(p.name)==os.getpid():continue
            try:
                a=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\x00') if x]
                if len(a)>1 and (a[1].endswith('resume_pixel_train.py') or (a[1].endswith('resume_eval.py') and any('/artifacts/resume/F' in x for x in a[2:]))):active=True
            except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        if not active:return
        time.sleep(5)
def execute(mode,steps,source):
    wait_for_existing_f_worker();cmd=[sys.executable,str(R/'scripts/resume_pixel_train.py'),'--mode',mode,'--source',source,'--steps',str(steps)]
    with (R/f'logs/resume/{mode}.log').open('a') as f:
        f.write(json.dumps(dict(command=cmd,time=time.time()))+'\n');f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True);subprocess.run([sys.executable,str(R/'scripts/resume_eval.py'),str(R/f'artifacts/resume/{mode}/model.pt')],stdout=f,stderr=subprocess.STDOUT,check=True)
for marker in ('resume_mechanism_lane0','resume_mechanism_lane1','resume_matched'):
    p=R/f'metrics/{marker}.json'
    while not p.exists():time.sleep(10)
    assert json.loads(p.read_text())['state']=='complete'
selection=json.loads((R/'metrics/vae_source_selection.json').read_text());source=selection['selected']['checkpoint'];wait_for_existing_f_worker()
for mode in ('F1','F2','F3'):execute(mode,50,source)
subprocess.run([sys.executable,str(R/'scripts/resume_pixels.py')],check=True)
scores=[]
for mode in ('F1','F2','F3'):
    rr=json.loads((R/f'artifacts/resume/{mode}/pixels.json').read_text());assert len(rr)==18;scores.append(dict(mode=mode,score=sum(r['psnr_y']-4*math.log(r['actual_bytes']) for r in rr)/18,screen_steps=50))
best_screen=max(scores,key=lambda x:x['score']);save(R/'metrics/vae_screen_selection.json',dict(candidates=scores,selected=best_screen,criterion='same 50-step development PSNR-Y - 4*ln(actual bytes); extend selected branch only; all screen weights/streams preserved'))
execute(best_screen['mode'],250,source)
subprocess.run([sys.executable,str(R/'scripts/resume_pixels.py')],check=True);subprocess.run([sys.executable,str(R/'scripts/resume_status.py')],check=True)
choices=[dict(model=selection['selected']['model'],checkpoint=source,steps='latent-codec source')]
for mode in ('F1','F2','F3'):
    out=R/f'artifacts/resume/{mode}';choices.append(dict(model=mode,checkpoint=str(out/'model.pt'),steps=json.loads((out/'training.json').read_text())['steps']))
for item in choices:
    rr=json.loads((Path(item['checkpoint']).parent/'pixels.json').read_text());assert len(rr)==18;item['score']=sum(r['psnr_y']-4*math.log(r['actual_bytes']) for r in rr)/18
best=max(choices,key=lambda x:x['score']);save(R/'metrics/final_model_selection.json',dict(candidates=choices,selected=best,criterion='PSNR-Y - 4*ln(actual bytes); common criterion before independent test; F screen matched at 50, only selected branch extended to 250',test_protocol=dict(quant_steps=[.5,.75,1.,1.5,2.,3.],h264_qp=[18,24,30,36,42,48,51],fps=16,resolution=[832,480],frames=17,bootstrap_seed=20261203),frozen_unix=time.time()));save(R/'metrics/resume_training_complete.json',dict(state='complete',independent_test_not_yet_used=True,screen_steps=50,long_candidate_steps=250))
