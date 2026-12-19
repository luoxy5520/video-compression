import json,csv,shutil,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];M=R/'metrics';dst=M/'resume_details';dst.mkdir(exist_ok=True);rows=[];summ=[];raw={}
for f in sorted((R/'artifacts/resume').glob('*/evaluation.json')):
    if f.parent.name.startswith('smoke'):continue
    a=json.loads(f.read_text());name=f.parent.name;raw[name]=a;config=json.loads((f.parent/'config.json').read_text());px=f.parent/'pixels.json';pixels=json.loads(px.read_text()) if px.exists() else [];pm={r['video']:r for r in pixels};training=json.loads((f.parent/'training.json').read_text());s=dict(model=name,n=len(a),pixels_n=len(pixels),steps=training['steps'],stage=training['stage'],parameters=training['parameters'],trainable_parameters=training['trainable_parameters'],seconds=training['seconds'])
    for key in ('actual_bytes','main_bytes','hyper_bytes','metadata_bytes','estimated_main_bits','latent_mse','cpu_encode_seconds'):s[key]=float(np.mean([r[key] for r in a]))
    s['psnr_y']=float(np.mean([r['psnr_y'] for r in pixels])) if len(pixels)==18 else None;s['psnr_rgb']=float(np.mean([r['psnr_rgb'] for r in pixels])) if len(pixels)==18 else None;s['ssim']=float(np.mean([r['ssim_rgb'] for r in pixels])) if len(pixels)==18 else None;s['reconstruction_unchanged']=all(r['reconstruction_equal_to_base'] for r in a);s['symbols_cdf_memory_exact']=all(r['symbols_cdf_memory_exact'] for r in a);summ.append(s)
    for r in a:rows.append(dict(model=name,video=r['video'],bytes=r['actual_bytes'],main=r['main_bytes'],hyper=r['hyper_bytes'],metadata=r['metadata_bytes'],latent_mse=r['latent_mse'],psnr_y=pm.get(r['video'],{}).get('psnr_y')))
    (dst/name).mkdir(exist_ok=True)
    for fn in ('config.json','training.json','curve.json','evaluation.json','pixels.json'):
        p=f.parent/fn
        if p.exists():shutil.copy2(p,dst/name/fn)
for filename,data in [('resume_summary',summ),('resume_rows',rows)]:
    (M/(filename+'.json')).write_text(json.dumps(data,indent=2))
    if data:
        with (M/(filename+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
rng=np.random.default_rng(20261203);comparisons=[]
for a,b in [('R2','R0'),('R3_A','R0'),('R3_A','R1_A'),('R4_A','R3_A'),('R5_A','R3_A'),('M2','R3_A'),('M4_bptt1','R3_A'),('M4_bptt2','R3_A'),('M4_bptt5','R3_A'),('M4_long','R3_A'),('H3','R1_A'),('H4','R4_A')]:
    if a not in raw or b not in raw or len(raw[a])!=18 or len(raw[b])!=18:continue
    bm={r['video']:r for r in raw[b]};equal=all(r['latent_mse']==bm[r['video']]['latent_mse'] for r in raw[a]);v=np.array([100*(1-r['actual_bytes']/bm[r['video']]['actual_bytes']) for r in raw[a]]);boot=rng.choice(v,size=(10000,18),replace=True).mean(1);comparisons.append(dict(candidate=a,reference=b,n=18,mean_byte_saving_percent=float(v.mean()),median=float(np.median(v)),ci95=[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))],equal_distortion=equal,interpretation='equal-quality probability gain' if equal else 'same checkpoint operating setup; NOT equal-quality RD gain'))
(M/'resume_comparison.json').write_text(json.dumps(comparisons,indent=2));print(json.dumps(summ,indent=2));print(json.dumps(comparisons,indent=2))
