import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];F=R/'figures';M=R/'metrics';F.mkdir(exist_ok=True)
def save(fig,name,rows):
    for ext in ('png','svg'):fig.savefig(F/f'{name}.{ext}',dpi=180)
    (F/f'{name}.json').write_text(json.dumps(rows,indent=2))
    if rows:
        with (F/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.close(fig)
with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'}):
    summary=json.loads((M/'summary.json').read_text());fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained');rows=[]
    for j,kind in enumerate(('A0','A1','A2','A3','A4','A5','A6')):
        d=next((s for s in summary if s['model']==kind+'_random_l16' and s['n']==18),None)
        if d is None:continue
        axs[0].scatter(d['actual_bytes'],d['latent_mse'],marker=['o','s','^','D','v','P','X'][j],label=kind)
        if d['pixels_n']==18:axs[1].scatter(d['actual_bytes'],d['psnr_y'],marker=['o','s','^','D','v','P','X'][j],label=kind)
        rows.append(dict(model=d['model'],bytes=d['actual_bytes'],latent_mse=d['latent_mse'],psnr_y=d['psnr_y'] if d['pixels_n']==18 else None))
    for ax in axs:ax.set_xlabel('Actual total bytes');ax.grid(alpha=.2);ax.legend()
    axs[0].set(ylabel='Latent MSE',title='Quantization / architecture controls');axs[1].set(ylabel='PSNR-Y (dB)',title='Lambda=16, 2,000 steps; 18 dev videos');save(fig,'quantization_controls',rows)
    fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');rows=[]
    for kind in ('A0','A1','A2','A3','A4','A5','A6'):
        p=R/'artifacts'/f'{kind}_random_l16/curve.json'
        if not p.exists():continue
        c=json.loads(p.read_text());ax.plot([x['step'] for x in c],[x['latent_mse'] for x in c],label=kind)
        rows += [dict(model=kind,step=x['step'],mode=x['mode'],rate=x['rate'],latent_mse=x['latent_mse']) for x in c]
    ax.set(xlabel='Optimizer step',ylabel='Training-sample latent MSE',title='Unsmooth traces; videos sampled cyclically, not validation loss');ax.legend();save(fig,'training_quantization',rows)
    p=M/'rd_paired.json'
    if p.exists():
        data=[r for r in json.loads(p.read_text()) if r['model']=='A3_random_l16' and r['metric']=='latent_mse'];fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');ax.scatter(range(len(data)),[r['saving_percent'] for r in data],marker='o');ax.axhline(0,color='black',ls='--');ax.set(xlabel='Comparable development video index',ylabel='Actual byte savings (%)',title=f'A3 vs I3 at matched latent MSE; {len(data)}/18 within measured support');save(fig,'per_video_rd_saving',data)
    hist=R.parent.parent/'experiment_2_2_unified_tp/results/all_rows.json'
    if hist.exists():
        old=json.loads(hist.read_text());fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained');rows=[]
        for group,marker,color in [('G0','o','#0072B2'),('G1','s','#D55E00'),('G2','^','#009E73')]:
            points=[]
            for lam in (16,128):
                rr=[r for r in old if r['method']==f'{group}_lambda{lam}'];points.append(dict(model=f'E2.2 {group}',lambda_z=lam,bytes=float(np.mean([r['actual_bytes'] for r in rr])),psnr_y=float(np.mean([r['psnr_y'] for r in rr]))))
            ax.plot([p['bytes'] for p in points],[p['psnr_y'] for p in points],marker=marker,color=color,ls='--',label=f'Historical {group} (2 points)');rows+=points
        for kind,marker,color in [('A0','D','#000000'),('A3','v','#CC79A7')]:
            rr=[s for s in summary if s['kind']==kind and s['n']==18 and s['pixels_n']==18 and s['initialization']=='random' and s['steps']==2000 and s['lr']==.001];rr.sort(key=lambda s:s['actual_bytes']);ax.plot([s['actual_bytes'] for s in rr],[s['psnr_y'] for s in rr],marker=marker,color=color,label='E2.3 '+kind);rows += [dict(model='E2.3 '+kind,lambda_z=s['lambda_z'],bytes=s['actual_bytes'],psnr_y=s['psnr_y']) for s in rr]
        ax.set(xlabel='Actual total bytes (log scale)',ylabel='PSNR-Y (dB)',title='18 historical development videos; no independent-test claim');ax.set_xscale('log');ax.legend();save(fig,'historical_rd_comparison',rows)
