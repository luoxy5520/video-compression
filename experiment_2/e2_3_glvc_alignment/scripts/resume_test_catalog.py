import sys,json,time,copy,hashlib,math,subprocess
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import Codec
from diagnose import restore_state,sha,save,atomic_torch

def make():
    existing=R/'metrics/test_catalog.json'
    if existing.exists():
        old=json.loads(existing.read_text())
        for c in old['cases']:
            if c['checkpoint']:assert sha(c['checkpoint'])==c['checkpoint_sha256']
        return
    p=R/'metrics/final_model_selection.json'
    while not p.exists() or not (R/'metrics/baseline_extension.json').exists() or not (R/'metrics/resume_seed_controls.json').exists() or not (R/'metrics/resume_spatial_control.json').exists():time.sleep(10)
    subprocess.run([sys.executable,str(R/'scripts/resume_pixels.py')],check=True)
    frozen=json.loads(p.read_text());qpoints=frozen['test_protocol']['quant_steps'];root=R/'artifacts/resume/test_models';root.mkdir(exist_ok=True);catalog=[];cache={}
    def modern(name,source,override=None):
        src=torch.load(source,map_location='cpu',weights_only=True)
        for q in qpoints:
            c=copy.deepcopy(src);c['config'].update(override or {});c['config']['quant_step']=q;key=sha(source)+'_'+str(q);ck=root/(hashlib.sha256(key.encode()).hexdigest()[:20]+'.pt')
            if not ck.exists():atomic_torch(ck,c)
            catalog.append(dict(model=name,family='modern',point=q,checkpoint=str(ck),checkpoint_sha256=sha(ck),source=str(source)))
    for bits in (2,3,4,5,6,8):catalog.append(dict(model='Uniform',family='uniform',point=bits,checkpoint=None,checkpoint_sha256=None))
    modern('I3_10k',R/'artifacts/resume/R0/model.pt')
    base=json.loads((R/'metrics/baseline_extension.json').read_text())['checkpoint'];config=json.loads((R/'configs/resume_R0.json').read_text());config['base']=base;m=Codec(config,initialize=True);m.eval();m.update();baseline=root/'I3_50k_source.pt';atomic_torch(baseline,dict(config=config,state=m.state_dict(),training=dict(stage='A',steps=50000)));modern('I3_50k',baseline)
    # Select prior/HEM globally on development score, before reading any independent-test output.
    def best(names):
        items=[]
        for name in names:
            f=R/f'artifacts/resume/{name}/pixels.json';rr=json.loads(f.read_text());assert len(rr)==18;items.append(dict(model=name,score=sum(r['psnr_y']-4*math.log(r['actual_bytes']) for r in rr)/18,checkpoint=str(f.parent/'model.pt')))
        return max(items,key=lambda x:x['score']),items
    prior,priors=best(['R3_A','R3_B','R3_long']);hem,hems=best(['H3','H4','H5','H5_noSpatial']);modern('Temporal',prior['checkpoint']);modern('GLVC_M5',R/'artifacts/resume/M5/model.pt');modern('HEM',hem['checkpoint']);alternative=hem
    if alternative['score']>frozen['selected']['score']:
        frozen['candidates'].append(dict(alternative,reason='additional matched spatial control, selected only on development before any test generation'))
        frozen['selected']=alternative;frozen['frozen_unix']=time.time();save(p,frozen)
    modern('Final',frozen['selected']['checkpoint'])
    tp2=R.parent/'training_diagnosis/checkpoints/extensions/D42_temporal5000/TP2.pt';old=torch.load(tp2,map_location='cpu',weights_only=False)
    for q in (1.,2.,4.,8.,16.,32.):
        c=copy.deepcopy(old);original=c['config']['step'];c['config']['reference_step']=original;c['config']['step']=original*q;ck=root/f'TP2_q{q:g}.pt';atomic_torch(ck,c);catalog.append(dict(model='TP2',family='tp2',point=q,checkpoint=str(ck),checkpoint_sha256=sha(ck),source=str(tp2)))
    g2=R.parent.parent/'experiment_2_2_unified_tp/artifacts/G2_lambda16/model.pt';g=torch.load(g2,map_location='cpu',weights_only=True)
    for q in qpoints:
        ck=root/f'G2_q{q:g}.pt';atomic_torch(ck,dict(state=g['state'],quant_step=q));catalog.append(dict(model='E22_G2',family='g2',point=q,checkpoint=str(ck),checkpoint_sha256=sha(ck),source=str(g2)))
    save(R/'metrics/test_catalog.json',dict(cases=catalog,prior_selection=dict(selected=prior,candidates=priors),hem_selection=dict(selected=hem,candidates=hems),protocol_frozen_unix=frozen['frozen_unix'],created_unix=time.time()));print('TEST_CATALOG',len(catalog),flush=True)
if __name__=='__main__':torch.set_num_threads(4);make()
