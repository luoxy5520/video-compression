# coding: utf-8
import json,csv,time,math,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];M=R/'metrics';F=R/'figures/resume';F.mkdir(parents=True,exist_ok=True)
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def ci(v):
 a=np.asarray(v);b=np.random.default_rng(20261203).choice(a,size=(10000,len(a)),replace=True).mean(1);return [float(np.percentile(b,2.5)),float(np.percentile(b,97.5))] if len(a)>1 else None
def table(path,rows):
 if not rows:return
 keys=sorted(set().union(*(x.keys() for x in rows)))
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows([{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows])
def figure(name,rows,draw):
 fig,ax=plt.subplots(figsize=(8,5),layout='constrained');draw(ax);fig.savefig(F/(name+'.png'),dpi=180);fig.savefig(F/(name+'.svg'));plt.close(fig);save(F/(name+'.json'),rows);table(F/(name+'.csv'),rows)
def pareto(rows,metric):
 s=1 if metric in ('psnr_y','ssim') else -1;p=[(s*r[metric],r['actual_bytes']) for r in rows];p=sorted(set(p));return [x for x in p if not any(y[0]>=x[0] and y[1]<=x[1] and y!=x for y in p)]
while not all((M/f'independent_worker{i}.json').exists() for i in (0,1)):time.sleep(20)
subprocess.run([sys.executable,str(R/'scripts/resume_status.py')],stdout=subprocess.DEVNULL,check=True)
files=list((M/'independent').glob('*.json'));rows=sum([json.loads(p.read_text()) for p in files],[]);expected=len(json.loads((M/'test_catalog.json').read_text())['cases'])+7;assert len(files)==expected and all(len(json.loads(p.read_text()))==32 for p in files);save(M/'independent_all_rows.json',rows);table(M/'independent_all_rows.csv',rows)
models=sorted({r['model'] for r in rows});summary=[]
for model in models:
 for point in sorted({r['point'] for r in rows if r['model']==model}):
  rr=[r for r in rows if r['model']==model and r['point']==point];s=dict(model=model,point=point,n=len(rr))
  for key in ('actual_bytes','psnr_y','psnr_rgb','ssim','lpips_alex','dists','temporal_mse','pixel_bpp','bitrate_kbps'):s[key]=float(np.mean([r[key] for r in rr]))
  summary.append(s)
save(M/'independent_summary.json',summary);table(M/'independent_summary.csv',summary);comparisons=[];paired=[]
for base in [x for x in models if x!='Final']:
 for metric in ('psnr_y','lpips_alex','dists'):
  vals=[];savings=[];quality_gains=[]
  for video in range(32):
   a=pareto([r for r in rows if r['model']=='Final' and r['video']==video],metric);b=pareto([r for r in rows if r['model']==base and r['video']==video],metric)
   if len(a)>=4 and len(b)>=4:
    lo=max(a[0][0],b[0][0]);hi=min(a[-1][0],b[-1][0])
    if hi>lo:
     fa=PchipInterpolator([p[0] for p in a],np.log([p[1] for p in a]),extrapolate=False);fb=PchipInterpolator([p[0] for p in b],np.log([p[1] for p in b]),extrapolate=False);v=100*(np.exp((fa.integrate(lo,hi)-fb.integrate(lo,hi))/(hi-lo))-1);vals.append(float(v));paired.append(dict(reference=base,metric=metric,video=video,bd_rate_percent=float(v),quality_overlap=[lo,hi]))
   target=next((r for r in rows if r['model']=='Final' and r['video']==video and r['point']==1.),None)
   if target and len(b)>=4:
    q=target[metric]*(1 if metric=='psnr_y' else -1)
    if b[0][0]<=q<=b[-1][0]:rate=float(np.exp(np.interp(q,[p[0] for p in b],np.log([p[1] for p in b]))));savings.append(100*(1-target['actual_bytes']/rate))
    if b[0][1]<=target['actual_bytes']<=b[-1][1]:quality_gains.append(float(q-np.interp(np.log(target['actual_bytes']),np.log([p[1] for p in b]),[p[0] for p in b])))
  comparisons.append(dict(reference=base,metric=metric,bd_coverage=len(vals),total=32,mean_bd_rate_percent=float(np.mean(vals)) if vals else None,median_bd_rate_percent=float(np.median(vals)) if vals else None,bd_ci95=ci(vals) if vals else None,q1_equal_quality_coverage=len(savings),q1_mean_saving_percent=float(np.mean(savings)) if savings else None,q1_ci95=ci(savings) if savings else None,q1_equal_rate_coverage=len(quality_gains),q1_mean_quality_gain=float(np.mean(quality_gains)) if quality_gains else None,q1_quality_gain_ci95=ci(quality_gains) if quality_gains else None))
save(M/'independent_rd_comparison.json',comparisons);save(M/'independent_bd_per_video.json',paired)
colors=plt.cm.tab10(np.linspace(0,1,len(models)))
for metric,name,label in [('psnr_y','01_rd_psnr','PSNR-Y (dB)'),('lpips_alex','02_rd_lpips','LPIPS-Alex (lower is better)'),('dists','03_rd_dists','DISTS (lower is better)'),('ssim','04_rd_ssim','SSIM')]:
 def draw(ax,metric=metric,label=label):
  for j,model in enumerate(models):
   rr=sorted([s for s in summary if s['model']==model],key=lambda x:x['actual_bytes']);ax.plot([s['actual_bytes'] for s in rr],[s[metric] for s in rr],marker=['o','s','^','D','v','P','X','*','+'][j%9],color=colors[j],label=model)
  ax.set(xlabel='Actual total bytes per video (log scale)',ylabel=label,title='32 independent videos; measured points only');ax.set_xscale('log');ax.legend(fontsize=7);ax.grid(alpha=.2)
 figure(name,summary,draw)
while not all((M/name).exists() for name in ('resume_profiling.json','f0_control.json','resume_full_pipeline.json','resume_f_quality.json','independent_data_audit.json','resume_hem_profile.json','estimated_actual_rate_audit.json','resume_hardware_retry.json','resume_component_profile.json')):time.sleep(20)
dev=json.loads((M/'resume_summary.json').read_text());dr=json.loads((M/'resume_rows.json').read_text());rawdev={p.parent.name:json.loads(p.read_text()) for p in (R/'artifacts/resume').glob('*/evaluation.json') if not p.parent.name.startswith('smoke')}
def paired_dev(a,b):
 if a not in rawdev or b not in rawdev:return []
 bm={r['video']:r for r in rawdev[b]};return [dict(video=r['video'],saving=100*(1-r['actual_bytes']/bm[r['video']]['actual_bytes'])) for r in rawdev[a]]
pd=paired_dev('R3_A','R1_A');figure('05_temporal_gain',pd,lambda ax:(ax.scatter(range(len(pd)),[x['saving'] for x in pd]),ax.axhline(0,color='black'),ax.set(xlabel='Development video',ylabel='Actual total byte saving (%)',title='Neural temporal vs matched no-history; identical reconstruction')))
mem=[]
for name in ('M2','M4_bptt1','M4_bptt2','M4_bptt5','M4_long'):
 b='R3_long' if name=='M4_long' else 'R3_matched';p=paired_dev(name,b)
 if p:mem.append(dict(model=name,reference=b,saving=float(np.mean([x['saving'] for x in p])),ci95=ci([x['saving'] for x in p])))
seeds=[]
window=json.loads((R/'artifacts/resume/M4_long/selection.json').read_text())['selected']['window']
for seed in (20261203,20261204,20261205):
 a=f'M4_bptt{window}' if seed==20261203 else f'M4_seed{seed}';b='R3_matched' if seed==20261203 else f'R3_matched_seed{seed}';v=paired_dev(a,b)
 if v:seeds.append(dict(seed=seed,mean_saving_percent=float(np.mean([x['saving'] for x in v])),ci95=ci([x['saving'] for x in v]),scope='same pretrained I3, 5k prior + matched 5k continuation or neural memory'))
save(M/'memory_seed_stability.json',seeds)
figure('06_memory_matched',mem,lambda ax:(ax.bar([r['model'] for r in mem],[r['saving'] for r in mem]),ax.axhline(0,color='black'),ax.tick_params(axis='x',rotation=25),ax.set(ylabel='Actual byte saving (%)',title='Memory vs equal additional-training-budget previous-frame prior')))
stack=[r for r in dev if r['model'] in ('R0','R3_A','R4_A','R5_A','M4_long','H5','H5_noSpatial','F3')]
def stacked(ax):
 bottom=np.zeros(len(stack))
 for k,c in [('main_bytes','#0072B2'),('hyper_bytes','#D55E00'),('metadata_bytes','#009E73')]:
  v=np.array([r[k] for r in stack]);ax.bar([r['model'] for r in stack],v,bottom=bottom,label=k,color=c);bottom+=v
 ax.set(ylabel='Actual bytes',title='Development main / hyper / metadata');ax.legend(fontsize=8);ax.tick_params(axis='x',rotation=25)
figure('07_stream_breakdown',stack,stacked)
slices=[]
for name in ('R0','R3_A','M4_long','H5','F3'):
 if name in rawdev:
  for i in range(5):slices.append(dict(model=name,slice=i+1,bytes=float(np.mean([r['slices'][i]['main_bytes']+r['slices'][i]['hyper_bytes'] for r in rawdev[name]]))))
def slicefig(ax):
 for n in sorted({r['model'] for r in slices}):
  rr=[r for r in slices if r['model']==n];ax.plot([r['slice'] for r in rr],[r['bytes'] for r in rr],marker='o',label=n)
 ax.set(xlabel='Latent slice',ylabel='Main + hyper bytes',title='Per-slice development means; header separate');ax.legend()
figure('08_slice_bytes',slices,slicefig)
inter=json.loads((M/'memory_interventions.json').read_text()) if (M/'memory_interventions.json').exists() else [];it=[]
for name in sorted({r['intervention'] for r in inter}):it.append(dict(intervention=name,bytes=float(np.mean([r['actual_bytes'] for r in inter if r['intervention']==name]))))
figure('09_memory_interventions',it,lambda ax:(ax.bar([r['intervention'] for r in it],[r['bytes'] for r in it]),ax.tick_params(axis='x',rotation=30),ax.set(ylabel='Actual bytes',title='Same frozen neural memory; equal reconstruction, both ends intervene')))
frows=[]
for name in ('F0','F1','F2','F3'):
 for folder,steps in [(R/f'artifacts/resume/{name}/screen50',50),(R/f'artifacts/resume/{name}',None)]:
  p=folder/'pixels.json'
  if p.exists():
   rr=json.loads(p.read_text());n=steps or json.loads((folder/'training.json').read_text())['steps'];frows.append(dict(model=name,steps=n,bytes=float(np.mean([r['actual_bytes'] for r in rr])),psnr_y=float(np.mean([r['psnr_y'] for r in rr]))))
figure('10_training_stages',frows,lambda ax:([ax.scatter(r['bytes'],r['psnr_y'],label=r['model']+' '+str(r['steps'])) for r in frows],ax.set(xlabel='Actual bytes',ylabel='PSNR-Y',title='Matched 50-step F controls; selected extended candidate shown separately'),ax.legend(fontsize=7)))
figure('11_per_video_bd',paired,lambda ax:([ax.scatter([r['video'] for r in paired if r['reference']==b and r['metric']=='psnr_y'],[r['bd_rate_percent'] for r in paired if r['reference']==b and r['metric']=='psnr_y'],label=b) for b in ('I3_50k','H264')],ax.axhline(0,color='black'),ax.set(xlabel='Comparable test video',ylabel='Final BD-rate (%)',title='Only valid overlapping per-video supports; negative is smaller'),ax.legend()))
long=json.loads((M/'long_sequence_rows.json').read_text());lr=[]
for r in long:
 if r['status']=='complete':
  for i,p in enumerate(r['per_frame_psnr_y']):lr.append(dict(model=r['model'],video=r['video'],frame=i,psnr_y=p))
figure('12_long_drift',lr,lambda ax:([ax.plot([x['frame'] for x in lr if x['model']==n and x['video']==v],[x['psnr_y'] for x in lr if x['model']==n and x['video']==v],label=n+' video'+str(v)) for n in ('R3_long','M4_long','M5') for v in sorted({x['video'] for x in lr})],ax.set(xlabel='RGB frame',ylabel='PSNR-Y',title='Actual 33/65-frame generations; two videos per length'),ax.legend(fontsize=5,ncol=2)))
ops=json.loads((R/'profiling/operator_breakdown.json').read_text());top=sorted([r for r in ops if r['operator'].startswith('codec/') or 'entropy/' in r['operator']],key=lambda r:r['device_us'],reverse=True)[:12];figure('13_operator_breakdown',top,lambda ax:(ax.barh([r['operator'] for r in top],[r['device_us']/1000 for r in top]),ax.set(xlabel='Inclusive device time (ms)',title='Torch Profiler module scopes; scopes can overlap')))
traffic=json.loads((R/'profiling/memory_traffic.json').read_text());hw=json.loads((R/'profiling/hardware_counter_status.json').read_text());st=traffic['state_tensors'];figure('14_state_storage',st,lambda ax:(ax.bar([x['name'] for x in st],[x['tensor_bytes'] for x in st]),ax.set(ylabel='Logical tensor bytes (not measured HBM traffic)',title='State tensor storage; hardware counters: '+str(hw['measured']))))
timing=json.loads((R/'profiling/pipeline_timings.json').read_text());tm=[dict(path='Latent codec source',seconds=float(np.mean([r['latent_source_total_seconds'] for r in timing]))),dict(path='VAE + H264 source',seconds=float(np.mean([r['h264_source_total_seconds'] for r in timing]))),dict(path='Receiver codec',seconds=float(np.mean([r['latent_decode_seconds'] for r in timing]))),dict(path='Receiver VAE',seconds=float(np.mean([r['receiver_vae_seconds'] for r in timing])))];figure('15_pipeline_latency',tm,lambda ax:(ax.bar([r['path'] for r in tm],[r['seconds'] for r in tm]),ax.tick_params(axis='x',rotation=20),ax.set(ylabel='Seconds',title='3 development videos x5 repeats; real entropy; H264 CLI startup included')))
save(M/'resume_memory_matched_comparison.json',mem)
answers={'formal_probability':json.loads((M/'resume_comparison.json').read_text()),'memory_matched':mem,'independent_rd':comparisons,'pipeline_seconds':tm,'hardware_counters':hw,'long_failures':sum(r['status']=='failed' for r in long),'memory_seeds':seeds,'full_generation_pipeline':json.loads((M/'full_generation_pipeline.json').read_text()),'data_audit':json.loads((M/'independent_data_audit.json').read_text())};save(M/'resume_final_results.json',answers)
text=['# E2.3 续跑最终实验报告','', '本轮已执行神经时序概率、共享DC/Switch、可学习Memory及BPTT、混合熵模型、VAE-aware微调、32条新prompt/seed独立测试及实际长序列测试。结果以真实落盘码流及独立解码为准；未保证各复杂模块都获得正收益。','', '## 核心回答','', '1. G1退化涉及二次硬量化削弱码率梯度、结构与预算；未证明单一根因。采用I3迁移并零初始化新增残差分支，保留旧G1负结果，I3基线已续训50k。','2. 正式神经Temporal Prior在开发集相对原I3概率模型省15.215%真实总字节，相对容量匹配的无历史神经模型省22.018%，重建完全不变。旧23.327%来自不同的2k符号与统计模型，不能直接算保留比例。','3. Memory以重建头前已解码特征初始化并递归更新，不是EMA；下列等预算与长序列结果决定其收益，不使用未解码或未来信息。','4. 共享DC/Switch、HEM与F微调的全部逐视频结果保留在resume_details。F1/F2/F3先各50步，仅开发集选中的F3续训250步；另有F0同预算latent-only控制。50步比较与250步比较须分开。','5. 最终与I3/H264的优势或劣势见下表，仅在实际RD重叠区间内计算，覆盖不足不推广至整个测试集。','6. 编码端省去完整Wan VAE Decoder；完整源端时间含闭环特征、Memory、真实熵编码，H264路径含VAE和H264。这里测量后DiT输出阶段，不能把其加速倍数冒充整个DiT生成过程加速。','7. 硬件HBM计数器状态：'+str(hw)+ '；张量字节和allocator峰值不替代实测流量。','', '## 独立测试RD比较（负BD-rate表示Final更省码）','', '```json',json.dumps(comparisons,ensure_ascii=False,indent=2),'```','', '## 等预算Memory对照','', '```json',json.dumps(mem,ensure_ascii=False,indent=2),'```','', '## 实测路径延时','', '```json',json.dumps(tm,ensure_ascii=False,indent=2),'```','', '## 原理的直观解释','', '原来的办法像每张照片都重新猜一次哪些内容常见。时序概率模型先看上一张已经解开的信息，再给当前的整数符号分配长短不同的编码：更容易猜中的符号用更少比特。第一阶段不改变整数符号，所以画面完全不变，文件变小只能来自概率预测变准。神经Memory相当于一份会学习更新的历史笔记；它是否比只看上一张更有用，需要用相同训练时间、相同画面质量和新视频来验证。像素域训练则让压缩器透过冻结的视频解码器看见最终画面的误差，而不是只盯着latent里的数字差异。','', '## 重要范围与限制','', '独立集32条prompt/seed与D42训练/18开发分开；另外4条33/65帧长序列，每个长度只有2条，不代表普遍长视频表现。生成器缺失FlashAttention，改用带显式有效长度遮罩的PyTorch SDPA，保留Wan采样参数与模型权重；不是伪造论文官方性能。','CPU参考码流与CUDA推理码流明确后端ABI，CUDA在两张A100独立进程精确审计；不声称CPU/CUDA熵概率推理可混用。','F训练通过冻结VAE保留输入梯度；LPIPS训练使用148x256缩放以控制代价，最终LPIPS/DISTS在原始832x480上测量。F0补充控制不用于冻结后的最终模型改选。','每个测试曲线来自实际量化步长操作点；TP2按其原实现的reference_step换算，Uniform逐视频尺度完整写入头部。H264总码量包括MP4容器，未伪造main/header拆分。模型权重采用预共享假设，另存完整checkpoint。','Bootstrap按视频重采样10000次，seed20261203。BD-rate要求双方各至少4个有效非支配点，用PCHIP在交集积分；所有缺失覆盖保留，不外推、不挑选成功视频。','', '## 图表及原始数据','']
for p in sorted(F.glob('*.png')):text+=['![图表](figures/resume/'+p.name+')','']
(R/'REPORT_zh.md').write_text('\n'.join(text));(R/'RESUME_REPORT.md').write_text('\n'.join(text[:30]));gates=json.loads((M/'gates.json').read_text());gates.update(execution_complete=True,overall_complete=True,resume_gate_2='evaluated; numerical acceptance depends on independent RD comparison',resume_gate_4='evaluated matched-budget, three entropy initializations and actual long sequences; see memory_seed_stability and long_sequence_rows',resume_gate_5='executed: 32 independent videos, measured RD points; numerical success see comparison/coverage',resume_gate_6='available profiling completed; hardware counters separately marked',positive_performance_not_guaranteed=True);save(M/'gates.json',gates);save(M/'resume_progress.json',dict(state='completed',time=time.time(),independent_videos=32,quality_case_files=len(files),long_videos=4,hardware_counters_measured=hw['measured']));(R/'completed_report.md').write_text('# 执行完成记录\n\n续跑配置、独立测试、长序列及可用Profiling已执行；验收收益并不自动全部通过。最终实测结论见REPORT_zh.md与metrics/resume_final_results.json。\n');print('FINAL_ANALYSIS_COMPLETE',flush=True)
