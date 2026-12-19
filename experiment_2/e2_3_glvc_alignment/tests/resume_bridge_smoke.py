import sys,json,subprocess,copy
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'))
from resume_test_worker import model,pack
from diagnose import records,tensor,save,atomic_torch
out=R/'artifacts/resume/bridge_smoke';out.mkdir(exist_ok=True);x=tensor(records()[1][0]);cases=[]
a=torch.load(R/'artifacts/resume/R3_A/model.pt',weights_only=True,map_location='cpu');a['config']['quant_step']=.75;atomic_torch(out/'modern.pt',a);cases.append(dict(model='modern',family='modern',point=.75,checkpoint=str(out/'modern.pt')))
g=torch.load(R.parent.parent/'experiment_2_2_unified_tp/artifacts/G2_lambda16/model.pt',weights_only=True,map_location='cpu');atomic_torch(out/'g2.pt',dict(state=g['state']));cases.append(dict(model='g2',family='g2',point=1.5,checkpoint=str(out/'g2.pt')))
t=torch.load(R.parent/'training_diagnosis/checkpoints/extensions/D42_temporal5000/TP2.pt',weights_only=False,map_location='cpu');original=t['config']['step'];t['config']['reference_step']=original;t['config']['step']=4*original;atomic_torch(out/'tp2.pt',t);cases.append(dict(model='tp2',family='tp2',point=4.,checkpoint=str(out/'tp2.pt')));cases.append(dict(model='uniform',family='uniform',point=4,checkpoint=None))
for case in cases:
    m=model(case);folder=out/case['model'];folder.mkdir(exist_ok=True);save(folder/'case.json',case);stats,z=pack(case,m,x,folder/'sequence.bin');save(folder/'jobs.json',[dict(stream=str(folder/'sequence.bin'),output=str(folder/'decoded.pt'),trace=str(folder/'trace.json'))]);subprocess.run([sys.executable,str(R/'scripts/resume_test_worker.py'),'decode',str(folder/'case.json'),str(folder/'jobs.json')],check=True);d=torch.load(folder/'decoded.pt',weights_only=True);assert torch.allclose(z,d,atol=2e-6,rtol=0);assert stats['trace']==json.loads((folder/'trace.json').read_text());print(case['model'],'BRIDGE_PASS',stats['actual_bytes'],flush=True)
save(R/'metrics/resume_bridge_smoke.json',dict(pass_gate=True,cases=4,independent_process=True))
