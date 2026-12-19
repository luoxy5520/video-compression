from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=root/'followup'
fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
s2=list(csv.DictReader((out/'stage2_summary.csv').open()))
labels=['P0','P3','budget8']
ax=axes[0]
vals=[float(next(r for r in s2 if r['label']==l)['lpips']) for l in labels]
ax.bar(['Baseline','Refresh / 3','Equal budget'],vals,color=['#777777','#0072b2','#999999'])
ax.set(ylabel='LPIPS (lower is better)',title='Four development videos')
s3=list(csv.DictReader((out/'stage3_summary.csv').open()))
labels=['oracle','random','H1','H1n','H2','H3']
axes[1].bar(labels,[float(next(r for r in s3 if r['label']==l)['lpips']) for l in labels],color=['#888888']*4+['#0072b2','#888888'])
axes[1].set(title='15% skipped on sparse steps',ylabel='LPIPS (lower is better)')
s4=list(csv.DictReader((out/'stage4_summary.csv').open()))
for ratio in (.1,.15,.2):
    group=[r for r in s4 if r['label'].startswith(f'H2_{ratio}_')]
    x=np.mean([float(r['ms']) for r in group])/1000
    y=np.mean([float(r['lpips']) for r in group])
    axes[2].scatter(x,y,color='#0072b2')
    axes[2].annotate(f'{ratio:.0%}',(x,y),xytext=(4,4),textcoords='offset points')
axes[2].set(title='H2 quality and latency',xlabel='20-step denoising (seconds)',ylabel='LPIPS',xlim=(11.1,11.8),ylim=(0,.135))
fig.savefig(root/'figures/followup_summary.png',dpi=160)
