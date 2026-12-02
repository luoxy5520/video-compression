import subprocess,sys
from train_temporal import R
from common import save
lane=int(sys.argv[1]); status=R/f'results/lane{lane}.json'
try:
    assert __import__('json').loads((R/'results/gate1.json').read_text())['pass_gate']
    for group in (['G0','G2'] if lane==0 else ['G1']):
        for lam in (16,128):
            save(status,dict(state='training',group=group,lambda_z=lam))
            subprocess.run([sys.executable,str(R/'train_temporal.py'),'--group',group,'--lambda-z',str(lam)],check=True)
            save(status,dict(state='evaluating',group=group,lambda_z=lam))
            subprocess.run([sys.executable,str(R/'eval_temporal.py'),str(R/f'artifacts/{group}_lambda{lam}/model.pt')],check=True)
    save(status,dict(state='complete'))
except Exception as e:
    save(status,dict(state='failed',error=str(e)));raise
