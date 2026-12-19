"""Finite observer for the current stage process; writes stage reports without selecting models."""
import os,json,time,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1]
pid=int(__import__('sys').argv[1])
def report():
 p=R/'metrics/stage_a_rows.json';rows=json.loads(p.read_text()) if p.exists() else []
 text=['# E2.4 阶段报告（自动更新）','', '实验仍处于 E2.4a 初筛；以下为开发集结果，未完成阶段不能视为最终结论。','', '|实验|已评视频|平均 latent MSE|平均 PSNR-Y|平均 LPIPS|','|---|---:|---:|---:|---:|']
 for id in dict.fromkeys(r['experiment'] for r in rows):
  rr=[r for r in rows if r['experiment']==id]
  def mean(k):
   v=[r[k] for r in rr if isinstance(r.get(k),(float,int))];return f'{statistics.mean(v):.6g}' if v else 'N/A'
  text.append(f'|{id}|{len(rr)}/18|{mean("latent_mse")}|{mean("psnr_y")}|{mean("lpips_alex")}|')
 text+=['','A0/A1 的 PSNR 为 reference（无穷大）；无量化实验不报告正式码率。','', '## 当前限制','A5 均匀量化+rANS、低损量化、Rate Loss 消融和 B–F 均未完成。当前数据不足以决定 10k/50k 或 D512。','', '## ELI5','先把取整这一步拿掉，检查网络本身能还原多少细节；再用大小不同的中间表示，判断是容量太小还是空间缩小丢失细节。只有后续真实码流测量才能说明压缩是否更划算。']
 tmp=R/'REPORT_zh.md.tmp';tmp.write_text('\n'.join(text)+'\n');tmp.replace(R/'REPORT_zh.md')
while True:
 report()
 try:os.kill(pid,0)
 except ProcessLookupError:break
 time.sleep(30)
report()
