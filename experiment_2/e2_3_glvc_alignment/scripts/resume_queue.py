import sys,os,json,time,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def save(name,**x):
    from diagnose import save as write
    write(R/'metrics'/name,dict(updated=time.time(),**x))
def run(name,kind,steps=5000,stage='A',init=None,bptt=1,lr=.001,seed=20261203):
    out=R/'artifacts/resume'/name;cmd=[sys.executable,str(R/'scripts/resume_train.py'),'--config',str(R/f'configs/resume_{kind}.json'),'--name',name,'--steps',str(steps),'--stage',stage,'--bptt',str(bptt),'--lr',str(lr),'--seed',str(seed)]
    if init:cmd+=['--init',str(R/f'artifacts/resume/{init}/model.pt')]
    (R/'logs/resume').mkdir(exist_ok=True)
    with (R/f'logs/resume/{name}.log').open('a') as f:
        f.write(json.dumps(dict(command=cmd,cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),time=time.time()))+'\n');f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        ev=out/'evaluation.json'
        if not ev.exists() or len(json.loads(ev.read_text()))!=18:subprocess.run([sys.executable,str(R/'scripts/resume_eval.py'),str(out/'model.pt')],stdout=f,stderr=subprocess.STDOUT,check=True)
    save('resume_progress.json',last_completed=name,state='executing',full_experiment_complete=False)
def wait(name):
    p=R/f'artifacts/resume/{name}/evaluation.json'
    while not p.exists() or len(json.loads(p.read_text()))!=18:time.sleep(10)
if __name__=='__main__':
    lane=int(sys.argv[1]);status=f'resume_lane{lane}.json'
    try:
        if lane==0:
            run('R0','R0',steps=0);run('R2','R2',steps=0);run('R3_A','R3');run('R3_B','R3',steps=2000,stage='B',init='R3_A',lr=.0001)
            run('R4_A','R4',init='R3_A');run('R4_B','R4',steps=2000,stage='B',init='R4_A',lr=.0001)
        else:
            run('R1_A','R1');run('R1_B','R1',steps=2000,stage='B',init='R1_A',lr=.0001)
            wait('R3_A');run('R5_A','R5',init='R3_A');run('R5_B','R5',steps=2000,stage='B',init='R5_A',lr=.0001)
        save(status,state='complete')
    except Exception as e:save(status,state='failed',error=str(e));raise
