import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); sets=sys.argv[2:]
rows=[]; steps=[]
for name in sets:
 p=root/'results'/name
 rows.extend(list(csv.DictReader((p/'per_sample_metrics.csv').open())))
 steps.extend(list(csv.DictReader((p/'per_step_metrics.csv').open())))
(root/'metrics').mkdir(exist_ok=True); (root/'figures').mkdir(exist_ok=True)
for name,data in [('per_sample_metrics',rows),('per_step_metrics',steps)]:
 with (root/'metrics'/f'{name}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
summary=[]; rng=np.random.default_rng(20261212)
for ratio in (.3,.5):
 data=[r for r in rows if float(r['skip_ratio'])==ratio]
 ids=sorted({r['sample'] for r in data})
 for metric in ('psnr_y','ssim','lpips','dists','latent_mse','denoising_ms'):
  vals={m:np.array([float(next(r for r in data if r['sample']==s and r['method']==m)[metric]) for s in ids]) for m in ('velocity','clean')}
  delta=vals['clean']-vals['velocity']; ci=np.percentile(delta[rng.integers(0,len(ids),(10000,len(ids)))].mean(1),[2.5,97.5])
  summary.append(dict(skip_ratio=ratio,metric=metric,n=len(ids),velocity_mean=vals['velocity'].mean(),clean_mean=vals['clean'].mean(),paired_delta=delta.mean(),ci_low=ci[0],ci_high=ci[1],worst_velocity=max(vals['velocity']),worst_clean=max(vals['clean'])))
with (root/'metrics/paired_bootstrap_ci.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
for axrow,ratio in zip(axs,(.3,.5)):
 for ax,metric in zip(axrow,('velocity_mse','clean_mse','trajectory_mse')):
  for method,color,style in [('velocity','#0072B2','-'),('clean','#D55E00','--')]:
   yy=[]
   for k in range(1,21):
    yy.append(np.mean([float(r[metric]) for r in steps if float(r['skip_ratio'])==ratio and r['method']==method and int(r['step'])==k]))
   ax.plot(range(1,21),yy,color=color,ls=style,label=method)
  ax.set(xlabel='Denoising step (1-based)',ylabel=metric,title=f'Skip {ratio:.0%}'); ax.legend(); ax.grid(alpha=.2)
fig.savefig(root/'figures/errors.png',dpi=180); fig.savefig(root/'figures/errors.svg')
print(json.dumps(summary,indent=2))
