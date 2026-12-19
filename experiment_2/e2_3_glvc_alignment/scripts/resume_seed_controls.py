import json,time
from resume_queue import R,run,save
p=R/'metrics/resume_mechanism_lane1.json'
while not p.exists():time.sleep(10)
assert json.loads(p.read_text())['state']=='complete'
window=json.loads((R/'artifacts/resume/M4_long/selection.json').read_text())['selected']['window']
try:
    for seed in (20261204,20261205):
        prior=f'R3_seed{seed}';run(prior,'R3',steps=5000,seed=seed)
        run(f'R3_matched_seed{seed}','R3',steps=5000,init=prior,seed=seed)
        run(f'M4_seed{seed}','M4',steps=5000,init=prior,bptt=window,seed=seed)
    save('resume_seed_controls.json',state='complete',seeds=[20261203,20261204,20261205],comparison_budget='5k prior + 5k matched prior or memory; final long candidates separately reported')
except Exception as e:save('resume_seed_controls.json',state='failed',error=str(e));raise
