"""Report actual complete rows only; within-video interpolation without extrapolation."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
out=R/'results';rows=[];summary=[];train={}
for g in ('G0','G1','G2'):
    for l in (16,128):
        name=f'{g}_lambda{l}';rr=json.loads((out/name/'rows.json').read_text());assert len(rr)==18;rows+=rr
        tr=json.loads((R/'artifacts'/name/'training.json').read_text());train[name]=tr
        summary.append(dict(method=name,parameters=tr['parameters'],steps=tr['steps'],**{k:float(np.mean([r[k] for r in rr])) for k in ('actual_bytes','main_bytes','hyper_bytes','metadata_bytes','latent_mse','psnr_y','psnr_rgb','ssim_rgb')}))
assert train['G1_lambda16']['parameters']==train['G2_lambda16']['parameters']
assert all(r['independent_process'] and r['max_error']<=1e-6 for r in rows)
(out/'gate2.json').write_text(json.dumps(dict(pass_gate=True,configurations=6,decoded_videos=len(rows),independent_decode_all=True,max_error=max(r['max_error'] for r in rows),all_torch_equal=all(r['forward_equal'] for r in rows),same_capacity_controls=True),indent=2))
(out/'all_rows.json').write_text(json.dumps(rows,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2))
with (out/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
for g,color,marker in [('G0','#0072B2','o'),('G1','#E69F00','s'),('G2','#009E73','^')]:
    rr=[r for r in summary if r['method'].startswith(g)];ax.plot([r['actual_bytes']/1000 for r in rr],[r['psnr_y'] for r in rr],color=color,marker=marker,label=g)
ax.set(xlabel='Mean complete stream size (kB, decimal)',ylabel='Mean PSNR-Y (dB)',title='18 historical development videos; 2 measured points per model');ax.legend();ax.grid(alpha=.2);fig.savefig(out/'rd_curve.png',dpi=180);fig.savefig(out/'rd_curve.svg');plt.close(fig)
comparisons=[]
for base in ('G0','G1'):
    for lam in (16,128):
        delta=[];saving=[]
        for r in [r for r in rows if r['method']==f'G2_lambda{lam}']:
            br=sorted([b for b in rows if b['method'].startswith(base+'_') and b['video']==r['video']],key=lambda b:b['actual_bytes'])
            # Two-point Pareto support only.
            if br[1]['psnr_y']<=br[0]['psnr_y']:continue
            bx=np.log([b['actual_bytes'] for b in br]);by=[b['psnr_y'] for b in br]
            if bx[0]<=np.log(r['actual_bytes'])<=bx[1]:delta.append(r['psnr_y']-float(np.interp(np.log(r['actual_bytes']),bx,by)))
            if by[0]<=r['psnr_y']<=by[1]:saving.append(100*(1-r['actual_bytes']/np.exp(np.interp(r['psnr_y'],by,bx))))
        comparisons.append(dict(base=base,lambda_z=lam,delta_psnr_y_mean=float(np.mean(delta)) if delta else None,delta_coverage=len(delta),byte_saving_mean_percent=float(np.mean(saving)) if saving else None,saving_coverage=len(saving)))
# Historical H.264: same per-video targets and only observed Pareto support.
historical=json.loads((R.parent/'experiment_2/training_diagnosis/results/development_pool/rows.json').read_text());h264=[]
for lam in (16,128):
    ratios=[]
    for r in [r for r in rows if r['method']==f'G2_lambda{lam}']:
        bs=sorted([b for b in historical if b['method'].startswith('H264_') and b['video']==r['video']],key=lambda b:b['actual_bytes']);pareto=[]
        for b in bs:
            if not pareto or b['psnr_y']>pareto[-1]['psnr_y']:pareto.append(b)
        if len(pareto)>1 and pareto[0]['psnr_y']<=r['psnr_y']<=pareto[-1]['psnr_y']:
            size=np.exp(np.interp(r['psnr_y'],[b['psnr_y'] for b in pareto],np.log([b['actual_bytes'] for b in pareto])));ratios.append(r['actual_bytes']/size)
    h264.append(dict(lambda_z=lam,coverage=len(ratios),median_byte_ratio=float(np.median(ratios)) if ratios else None,mean_byte_ratio=float(np.mean(ratios)) if ratios else None))
(out/'comparisons.json').write_text(json.dumps(dict(comparisons=comparisons,h264=h264),indent=2))
gate=json.loads((out/'gate1.json').read_text());text=['# E2.2 Unified Intra/Inter + Closed-loop Temporal Prior','', '当前结论基于 18 条历史开发集，尚未在独立测试集验证。', '', '## 协议与门禁', '',f'Gate 1 PASS：100步，独立进程解码；torch.equal={gate["torch_equal"]}，最大误差={gate["max_error"]}；{gate["main_bytes"]}+{gate["hyper_bytes"]}+{gate["metadata_bytes"]}={gate["actual_bytes"]} Bytes。', '', 'Gate 2 PASS：6配置 × 18视频；每个配置固定D42、seed=20261202、2000步、Adam lr=0.001，Latent RD=bits/latent element + lambda*MSE。G0原始I3；G1/G2相同结构与参数量，从相同随机初始化开始；G1将ctx_net输出置零（后续卷积偏置保留）。首片intra，后4片inter。历史仅来自硬量化重建，detach；当前帧STE，无跨帧BPTT。独立辅助Adam仅更新quantiles，主/辅助参数互斥。', '', '评价使用每条视频的独立子进程真实码流解码输出；冻结原生Wan VAE，RGB8，limited BT709 PSNR-Y，RGB PSNR与SSIM。每切片main/hyper统计见all_rows.json，metadata为完整序列头，不任意分摊。模型大小不计入每视频码率。', '', '## 实测均值（18视频）', '', '|模型|参数量|Bytes|main|hyper|metadata|Latent MSE|PSNR-Y|PSNR-RGB|SSIM|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in summary:text.append(f'|{r["method"]}|{r["parameters"]}|'+ '|'.join(f'{r[k]:.5f}' for k in ('actual_bytes','main_bytes','hyper_bytes','metadata_bytes','latent_mse','psnr_y','psnr_rgb','ssim_rgb'))+'|')
text+=['','G0沿用原I3噪声量化训练，G1/G2使用相同硬量化STE；G2/G0包含架构和训练方式差异，严格纯时序净收益以G2/G1为准。','','![RD curve](results/rd_curve.png)','','曲线为每组两个实测点的连线；均值为18视频算术平均，无误差棒。比较在逐视频PSNR对log(Bytes)线性插值、Pareto支持内进行，不外推；覆盖率少时不能推及全开发集。','','## G2 对照净收益','','```json',json.dumps(comparisons,indent=2),'```','','## 历史 H.264 同质量字节比参考','','比值<1表示G2更小；使用历史H264 medium多QP记录，非本轮重编码。','','```json',json.dumps(h264,indent=2),'```','','## 判断与后续','','两点2000步只支持有限预算下的机制验证，不能代表收敛后的上限。先依据G2/G1实测净收益及覆盖率增加码率点与训练步数，再评估MV/Skip头；本轮不直接追加复杂头或像素微调。所有权重与码流留存113Server的本实验artifacts目录。']
(R/'REPORT_E2_2.md').write_text('\n'.join(text)+'\n')

paired=[]
for lam in (16,128):
    for r in [r for r in rows if r['method']==f'G2_lambda{lam}']:
        b=next(b for b in rows if b['method']==f'G1_lambda{lam}' and b['video']==r['video'])
        paired.append(dict(lambda_z=lam,video=r['video'],g2_minus_g1_psnr_y=r['psnr_y']-b['psnr_y'],g2_vs_g1_byte_saving_percent=100*(1-r['actual_bytes']/b['actual_bytes'])))
(out/'paired_same_lambda.json').write_text(json.dumps(paired,indent=2))
with (R/'REPORT_E2_2.md').open('a') as f:
    f.write('\n## 相同lambda直接配对（不等同于同质量比较）\n\n')
    for lam in (16,128):
        p=[r for r in paired if r['lambda_z']==lam];gain=float(np.mean([r['g2_minus_g1_psnr_y'] for r in p]));saving=float(np.mean([r['g2_vs_g1_byte_saving_percent'] for r in p]));both=sum(r['g2_minus_g1_psnr_y']>=0 and r['g2_vs_g1_byte_saving_percent']>=0 for r in p)
        f.write(f'- lambda={lam}：G2-G1平均PSNR-Y {gain:+.3f} dB，逐视频省字节均值{saving:+.2f}%，同时不降质且不增码率{both}/18。\n')
    f.write('\n若G2相对G1没有稳定的同质量省码率，不能宣称已证明纯时序增益。当前先扩充训练预算与RD点，暂不接入MV/Skip；负向与不覆盖结果均保留。\n')
report=R/'REPORT_E2_2.md'
s=report.read_text();finding='''## 本轮结论

闭环可解码性与机制门禁通过；2000步预算下尚未证明稳定的纯时序省码率。G2相对G1同lambda的质量有提高，但低码率伴随码量增加，中码率的质量与字节收益仍不稳定；同质量插值仅4/18条，不能代表全开发集。G2两个点均在均值Bytes/PSNR-Y平面上被G0低码率点支配（G0码流更小且PSNR-Y更高），因此本轮整体方案未胜过原始I3。

G2的lambda=128点与lambda=16点几乎重合，无法形成有充分覆盖的RD区间。建议先诊断收敛、量化训练与RD单位，再延长训练并增加码率点；暂不接入MV/Skip或像素域微调。H.264历史曲线与本轮G2质量没有有效插值覆盖（0/18），因此同质量字节比为不可计算，不能据此比较优劣。

'''
s=s.replace('## 协议与门禁',finding+'## 协议与门禁');report.write_text(s)
