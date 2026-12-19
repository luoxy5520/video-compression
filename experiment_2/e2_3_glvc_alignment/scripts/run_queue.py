import sys,subprocess,json,time,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];(R/'logs').mkdir(exist_ok=True)
def run(name,kind,steps=2000,lam=16,lr=.001,init=None,limit=18):
    out=R/'artifacts'/name
    if (out/'evaluation.json').exists() and len(json.loads((out/'evaluation.json').read_text()))==limit:return
    cmd=[sys.executable,str(R/'scripts/diagnose.py'),'--name',name,'--kind',kind,'--steps',str(steps),'--lam',str(lam),'--lr',str(lr),'--eval-limit',str(limit)]
    if init:cmd+=['--init',str(init)]
    with (R/'logs'/f'{name}.log').open('w') as f:
        f.write(json.dumps(dict(command=cmd,env_cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),started=time.time()))+'\n');f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    lane=int(sys.argv[1])
    if lane==0:
        for kind in ('A0','A1','A2'):run(kind+'_random_l16',kind)
        for lam in (1,4,64,256):run('A0_random_l'+str(lam),'A0',lam=lam)
    else:
        for kind in ('A3','A4','A5'):run(kind+'_random_l16',kind)
        for lr in (.0003,.0001):run('A3_lr'+str(lr),'A3',steps=2000,lr=lr)
        for kind in ('A0','A3','A4','A5'):run(kind+'_transfer_l16',kind,init=R.parent.parent/'experiment_2_2_unified_tp/artifacts/G0_lambda16/model.pt')
    (R/'metrics').mkdir(exist_ok=True);(R/'metrics'/f'lane{lane}.json').write_text(json.dumps(dict(state='complete',time=time.time())))
