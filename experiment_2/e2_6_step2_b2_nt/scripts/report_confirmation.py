"""Paired descriptive statistics for the frozen 18-video development check."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'followup'
rows=[]
for directory in sorted([*(out/'stage3').glob('sample_*'),*(out/'stage5').glob('sample_*')]):
    h=json.loads((directory/'H2.json').read_text())
    o=json.loads((directory/'oracle.json').read_text())
    assert h['active']==o['active'] and h['policy']==[0,0,3] and h['ratio']==.15
    rows.append({'sample':h['sample'],'source':directory.parent.name,'full_ms':h['full_ms'],
                 **{m+'_'+key:r[key] for m,r in [('H2',h),('oracle',o)] for key in ('lpips','psnr_y','ssim','dists','ms')}})
assert len({r['sample'] for r in rows})==len(rows)==18
with (out/'development18.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rng=np.random.default_rng(20261212)
indices=rng.integers(0,18,size=(10000,18))
report=['# 完整 18 条开发视频确认','', '冻结配置 P3 + H2，稀疏步跳过 15%，每三个去噪步做一次全量刷新。18 条包含前期筛选的 4 条及新增的 14 条。每条使用相同 prompt、seed 和稀疏预算比较 H2 与离线 Oracle。','',
        '|指标|H2 均值|H2 中位数|H2 最差视频|Oracle 均值|配对差值 H2−Oracle 的 95% 区间|','|---|---:|---:|---|---:|---|']
for key in ('lpips','psnr_y','ssim','dists','ms'):
    h=np.array([r['H2_'+key] for r in rows]);o=np.array([r['oracle_'+key] for r in rows])
    lo,hi=np.percentile((h-o)[indices].mean(axis=1),[2.5,97.5])
    worst=int(np.argmin(h) if key in ('ssim','psnr_y') else np.argmax(h))
    report.append(f"|{key}|{h.mean():.4f}|{np.median(h):.4f}|{rows[worst]['sample']} ({h[worst]:.4f})|{o.mean():.4f}|[{lo:.4f}, {hi:.4f}]|")
report+=['','区间由 10000 次逐视频配对重采样得到。ms 表示完整 20 步去噪。18 条的全量参考还记录了离线速度历史，正式加速结论采用 Stage 4 独立三次全量计时。']
(root/'DEVELOPMENT18_zh.md').write_text('\n'.join(report)+'\n')
