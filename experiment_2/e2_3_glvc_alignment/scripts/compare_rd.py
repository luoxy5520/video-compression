"""Per-video interpolation inside observed Pareto support only. No extrapolation."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];M=R/'metrics';summary=json.loads((M/'summary.json').read_text());rng=np.random.default_rng(20261202)
def ci(vals):
    if len(vals)<2:return None
    a=np.asarray(vals);b=rng.choice(a,size=(10000,len(a)),replace=True).mean(1);return [float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
def points(kind,metric,video):
    out=[]
    for s in summary:
        if s['kind']!=kind or s['steps']!=2000 or s['initialization']!='random' or s['lr']!=.001 or s['n']!=18:continue
        f=R/'artifacts'/s['model']/('pixels.json' if metric=='psnr_y' else 'evaluation.json')
        if not f.exists():continue
        rr=json.loads(f.read_text())
        if len(rr)!=18:continue
        r=next(r for r in rr if r['video']==video);quality=r[metric] if metric=='psnr_y' else -r[metric];out.append((quality,r['actual_bytes']))
    # Retain only points not dominated by another measured operating point.
    out=[p for p in out if not any(q[0]>=p[0] and q[1]<=p[1] and q!=p for q in out)];return sorted(out)
results=[];paired=[]
for s in summary:
    if s['kind']!='A3' or s['steps']!=2000 or s['initialization']!='random' or s['lr']!=.001 or s['n']!=18:continue
    for metric in ('latent_mse','psnr_y'):
        f=R/'artifacts'/s['model']/('pixels.json' if metric=='psnr_y' else 'evaluation.json')
        if not f.exists():continue
        rows=json.loads(f.read_text())
        if len(rows)!=18:continue
        ratios=[]
        for row in rows:
            pts=points('A0',metric,row['video']);q=row[metric] if metric=='psnr_y' else -row[metric]
            if len(pts)<4 or not pts[0][0]<=q<=pts[-1][0]:continue
            ref=float(np.exp(np.interp(q,[x[0] for x in pts],np.log([x[1] for x in pts]))));saving=100*(1-row['actual_bytes']/ref);ratios.append(saving);paired.append(dict(model=s['model'],metric=metric,video=row['video'],saving_percent=saving,reference_interpolated_bytes=ref,actual_bytes=row['actual_bytes']))
        results.append(dict(model=s['model'],metric=metric,coverage=len(ratios),total_videos=18,coverage_fraction=len(ratios)/18,mean_saving_percent=float(np.mean(ratios)) if ratios else None,median_saving_percent=float(np.median(ratios)) if ratios else None,bootstrap95_ci=ci(ratios) if ratios else None))
(M/'rd_paired.json').write_text(json.dumps(paired,indent=2));(M/'rd_comparison.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
