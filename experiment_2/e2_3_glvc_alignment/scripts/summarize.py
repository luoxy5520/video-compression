import json,csv,hashlib,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];M=R/'metrics';F=R/'figures';M.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
def dump(name,x):(M/name).write_text(json.dumps(x,indent=2,allow_nan=False))
def csvsave(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def figsave(fig,name,rows):
    for ext in ('png','svg'):fig.savefig(F/f'{name}.{ext}',dpi=180)
    csvsave(F/f'{name}.csv',rows);(F/f'{name}.json').write_text(json.dumps(rows,indent=2));plt.close(fig)
rows=[];summ=[];raw={}
for p in sorted((R/'artifacts').glob('*/evaluation.json')):
    if p.parent.name.startswith('smoke'):continue
    a=json.loads(p.read_text());cfg=json.loads((p.parent/'config.json').read_text());name=p.parent.name;raw[name]=a
    pix=p.parent/'pixels.json';px=json.loads(pix.read_text()) if pix.exists() else [];pm={x['video']:x for x in px}
    for r in a:rows.append(dict(model=name,kind=cfg['kind'],steps=cfg['steps'],lambda_z=cfg['lam'],lr=cfg['lr'],initialization='transfer' if cfg['init'] else 'random',video=r['video'],actual_bytes=r['actual_bytes'],bits_per_latent_element=8*r['actual_bytes']/(5*16*60*104),pixel_bpp=8*r['actual_bytes']/(17*480*832),bitrate_kbps=8*r['actual_bytes']/1000/(17/16),main_bytes=r['main_bytes'],hyper_bytes=r['hyper_bytes'],metadata_bytes=r['metadata_bytes'],latent_mse=r['latent_mse'],psnr_y=pm.get(r['video'],{}).get('psnr_y'),psnr_rgb=pm.get(r['video'],{}).get('psnr_rgb'),ssim=pm.get(r['video'],{}).get('ssim_rgb')))
    sub=[x for x in rows if x['model']==name];s=dict(model=name,kind=cfg['kind'],steps=cfg['steps'],lambda_z=cfg['lam'],lr=cfg['lr'],initialization='transfer' if cfg['init'] else 'random',n=len(a),pixels_n=len(px))
    for k in ('actual_bytes','main_bytes','hyper_bytes','metadata_bytes','latent_mse','psnr_y','psnr_rgb','ssim'):
        v=[x[k] for x in sub if x[k] is not None];s[k]=float(np.mean(v)) if v else None
    training=json.loads((p.parent/'training.json').read_text());s['parameters']=training['parameters'];s['model_file_bytes']=(p.parent/'model.pt').stat().st_size;s['training_seconds']=training['seconds'];s['peak_cuda_bytes']=training['peak_cuda_bytes'];summ.append(s)
dump('summary.json',summ);csvsave(M/'summary.csv',summ);csvsave(M/'all_rows.csv',rows)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#000000'];markers=['o','s','^','D','v','P','X']
for quality,label,file in [('latent_mse','Latent MSE (lower is better)','rd_latent'),('psnr_y','PSNR-Y (dB)','rd_psnr')]:
    fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');points=[]
    for j,kind in enumerate(['A0','A1','A2','A3','A4','A5','A6']):
        data=[s for s in summ if s['kind']==kind and s['initialization']=='random' and s['steps']==2000 and s['lr']==.001 and s['n']==18 and s[quality] is not None and (quality=='latent_mse' or s['pixels_n']==18)];data.sort(key=lambda x:x['actual_bytes'])
        if data:ax.plot([s['actual_bytes'] for s in data],[s[quality] for s in data],marker=markers[j],color=colors[j],label=kind);points+=data
    ax.set(xlabel='Actual total bytes per video (log scale)',ylabel=label,title='D42 training / 18 historical development videos; 2,000 steps');ax.set_xscale('log');ax.grid(alpha=.2);ax.legend();figsave(fig,file,points)
data=[s for s in summ if s['n']==18 and s['steps']==2000 and s['lambda_z']==16 and s['lr']==.001 and s['initialization']=='random']
fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained');bottom=np.zeros(len(data))
for k,label,color in [('main_bytes','Main','#0072B2'),('hyper_bytes','Hyper','#D55E00'),('metadata_bytes','Metadata','#009E73')]:
    val=np.array([s[k] for s in data]);ax.bar([s['kind'] for s in data],val,bottom=bottom,label=label,color=color);bottom+=val
ax.set(ylabel='Actual bytes per video',title='Lambda=16, 2,000 steps; means over 18 videos');ax.legend();figsave(fig,'stream_composition',data)
fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');points=[]
for j,kind in enumerate(('A0','A3')):
    data=[s for s in summ if s['kind']==kind and s['n']==18 and s['steps']==2000 and s['lr']==.001 and s['initialization']=='random'];data.sort(key=lambda x:x['lambda_z']);ax.plot([s['lambda_z'] for s in data],[s['actual_bytes'] for s in data],marker=markers[j],color=colors[j],label=kind);points+=data
ax.set(xlabel='Lambda (log scale)',ylabel='Actual total bytes per video',title='Rate control; no extrapolation');ax.set_xscale('log');ax.legend();figsave(fig,'lambda_bytes',points)
fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained');points=[]
for j,kind in enumerate(('A0','A1','A2','A3','A4','A5','A6')):
    name=kind+'_random_l16'
    if name not in raw or len(raw[name])!=18:continue
    val=np.mean([[s['main_bytes']+s['hyper_bytes'] for s in r['slices']] for r in raw[name]],axis=0);ax.plot(range(1,6),val,marker=markers[j],color=colors[j],label=kind)
    points += [dict(model=name,slice=t+1,main_plus_hyper_bytes=float(v)) for t,v in enumerate(val)]
ax.set(xlabel='Latent slice',ylabel='Main + hyper bytes (metadata separate)',title='Per-slice means; lambda=16, 2,000 steps');ax.legend();figsave(fig,'slice_bytes',points)
fixed=[]
if (M/'fixed_symbols.json').exists():
    fixed=json.loads((M/'fixed_symbols.json').read_text());stats=[];base={r['video']:r for r in fixed if r['mode']=='none'};rng=np.random.default_rng(20261202)
    for mode in ('none','previous','recurrent','hyper_previous'):
        r=[x for x in fixed if x['mode']==mode]
        if not r:continue
        vals=np.array([100*(1-x['total_bytes']/base[x['video']]['total_bytes']) for x in r]);boots=np.mean(rng.choice(vals,size=(10000,len(vals)),replace=True),axis=1);stats.append(dict(mode=mode,n=len(r),main_bytes=float(np.mean([x['main_bytes'] for x in r])),hyper_bytes=float(np.mean([x['hyper_bytes'] for x in r])),metadata_bytes=float(np.mean([x['metadata_bytes'] for x in r])),cross_entropy_bits_per_main_symbol=float(np.mean([x['estimated_main_bits']/(5*32*30*52) for x in r])),actual_bytes=float(np.mean([x['total_bytes'] for x in r])),saving_percent=float(vals.mean()),ci_low=float(np.percentile(boots,2.5)),ci_high=float(np.percentile(boots,97.5))))
    dump('fixed_symbol_summary.json',stats);fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');ax.bar([x['mode'] for x in stats],[x['actual_bytes'] for x in stats],color=colors[:4]);ax.set(ylabel='Actual total bytes',title='Fixed integer symbols; fitted diagnostic priors');figsave(fig,'fixed_symbols',stats)
# An explicit status report, never equates unfinished stages to successful experiments.
lines=['# E2.3 执行报告（基础门禁诊断）','',f'生成时间 Unix {time.time():.0f}。本报告随完成的数据更新；只报告已实测结果。','',
'当前尚未完成全部 E2.3。GLVC 核心机制尚未完整实现；本轮首先诊断基础共享 Codec，不能将 G1/G2 或简单递归概率对照称为 GLVC 复现。是否超过 I3、Memory 是否减少码率、完整时序上下文收益及 H.264 同质量优劣，须在相应门禁和完整评价后判断。编码脚本不调用 Wan VAE Decoder，像素评价在接收端使用冻结原生 Wan VAE；尚无本轮完整流水线加速证据。体系结构加速方向待最终有效模型 profiling 决定。','',
'## 协议与修复','',
'D42训练、18条历史开发集，batch=1视频（5×16×60×104 latent），seed=20261202。源17帧视频与5片latent分开记录。主/超rate同以源latent元素数为分母；主/aux优化器互斥。随机初始化与I3权重迁移分开报告。所有码率均为落盘真实熵码流（含metadata），模型作为预共享资产不计入每视频码率；模型权重与训练状态保存在artifacts。','',
'发现历史G1/G2在STE之后通过training=False概率接口再次硬量化，明显削弱编码器码率梯度。修正为直接likelihood；历史参数与结果未覆盖。gradient_probe记录残余梯度，不能称历史梯度严格为零。该证据证明存在训练路径问题，不足以将全部退化归因于单一因素。','',
'## 实测结果','',
'表内PSNR只有pixels_n=18才是完整18视频均值；其他为暂未完成的像素评价，不能与完整均值比较。没有从estimated bits替代actual bytes。','',
'|配置|初始化|步数|lambda|LR|视频数|Bytes|MSE|像素数|PSNR-Y|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for s in summ:lines.append(f"|{s['model']}|{s['initialization']}|{s['steps']}|{s['lambda_z']}|{s['lr']}|{s['n']}|{s['actual_bytes']:.1f}|{s['latent_mse']:.6f}|{s['pixels_n']}|{s['psnr_y'] if s['pixels_n']==18 else '未完成'}|")
lines+=['','## 固定符号概率实验','',
'固定同一A0编码器和硬量化整数y；用训练集拟合无历史、上一符号切片、EMA递归符号状态，以及hyper+上一片预测器。均值取整保持符号及重建完全不变，尺度使用CompressAI整数CDF表。每条码流独立进程解码并torch.equal验证。这是低容量统计诊断，递归EMA不是GLVC神经Memory Adaptor；不能以此宣称C3或Gate4通过。Hyper配置计入真实辅助码量与头部，独立模型参数按预共享处理。']
if fixed:lines+=['','```json',json.dumps(stats,indent=2,ensure_ascii=False),'```']
lines+=['','## 门禁与限制','',
'Gate 1：独立进程解码结果见各evaluation.json；精确主/超符号、CDF索引与表的核验见metrics/symbol_audit.json，覆盖范围以文件列出的模型/切片为准。','',
'Gate A / Gate 2：需同时有足够RD点、稳定趋势、共享Codec接近I3与明确诊断。目前不因完成若干2k筛选就宣称收敛或通过。未经过完整像素RD配对与覆盖率核验的配置，不计算BD-rate。','',
'Gate 3–5 尚未验收。B1–B3、C1–C3神经循环Memory/BPTT、D1/D2分别训练、HEM、VAE-aware像素损失、独立32条测试、三seed与T=9/17及体系结构profiling尚未执行；按基础门禁依赖保留。没有伪造对应图表或用理论tensor大小冒充HBM实测。历史H.264仅作旧结果背景，不作为本轮新测量。','',
'2k为筛选；10k为中期验证，50k/100k收敛尚未执行。当前数据只支持开发阶段结论，不支持最终独立泛化结论。LPIPS/DISTS/完整流水线延时和实测HBM暂缺，不能据此宣称感知收益或加速。','',
'图中每条线只连接实测点，未外推；单位为实际Bytes/视频，不替代pixel bpp/kbps。固定符号置信区间按独立视频对比值进行10,000次bootstrap，seed20261202；其余图为开发集算术均值，原始逐视频值保存在metrics/all_rows.csv。','',
'## 文件与复现','',
'训练命令与启动记录：logs/*首行；配置/逐100步Loss/更新幅度/梯度诊断/训练时间/peak显存：artifacts/各配置；权重含训练主aux优化器与RNG快照。环境与源码哈希：metrics/environment.json。远端源树没有.git，不能伪造远端commit。原始实验要求：EXPERIMENT_PLAN.md；论文机制核对：paper_alignment.md；代码运行入口：README.md。','',
'![RD latent](figures/rd_latent.png)','![RD PSNR](figures/rd_psnr.png)','![Stream composition](figures/stream_composition.png)','![Lambda](figures/lambda_bytes.png)','![Slices](figures/slice_bytes.png)']
if fixed:lines+=['![Fixed symbols](figures/fixed_symbols.png)']
(R/'REPORT_zh.md').write_text('\n'.join(lines)+'\n');(R/'completed_report.md').write_text('当前交付为E2.3a基础门禁诊断及固定符号实验；完整E2.3未完成。详细实测与未执行项目见REPORT_zh.md。\n');dump('figure_provenance.json',dict(source='artifacts/*/evaluation.json and pixels.json; metrics/fixed_symbols.json',aggregation='per-video arithmetic mean; incomplete pixel cohorts explicitly labeled',bootstrap_unit='video',bootstrap_seed=20261202,formats=['PNG','SVG'],no_extrapolation=True))
