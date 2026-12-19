import json,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];M=R/'metrics';summary=json.loads((M/'summary.json').read_text());symbols=json.loads((M/'symbol_audit.json').read_text());fixed=json.loads((M/'fixed_symbol_summary.json').read_text());comparisons=json.loads((M/'rd_comparison.json').read_text());done=[s for s in summary if s['n']==18 and s['pixels_n']==18];audit={s['model'] for s in symbols if s.get('videos')==18 and s['main_hyper_symbols_exact'] and s['cdf_indexes_tables_exact']};gate1=len(done)==len(summary) and all(s['model'] in audit for s in done);frames=sum(s['n']*5 for s in done)
def fmt(x):return f'{x:.3f}' if isinstance(x,(float,int)) else str(x)
p=next(x for x in fixed if x['mode']=='previous');recur=next(x for x in fixed if x['mode']=='recurrent');hyper=next(x for x in fixed if x['mode']=='hyper_previous');lookup={s['model']:s for s in summary};old=(R/'REPORT_zh.md').read_text();body=old[old.index('## 协议与修复'):]
head=['# E2.3 实测报告：基础 Codec 门禁诊断与固定符号概率建模','',
'**完整 E2.3 尚未完成；基础共享 Codec 的稳定 RD 门禁尚未确认通过，因此本轮没有越过门禁启动正式神经 Memory/HEM/像素微调。以下是已实际执行的开发阶段实验，不是最终独立测试报告。**','',
'## 首要问题的回答','',
'|问题|实测结论|','|---|---|',
'|真正实现 GLVC 核心机制？|尚未。复用了简化共享 Codec 进行基础诊断；没有将上一片参考或 EMA 概率对照冒充 GLVC 重建头前特征的循环 Memory。|',
'|是否超过原始 I3？|没有建立跨 RD 区间的稳定优势。低码率个别点有收益，中高码率点退化；随机初始化与迁移训练分开列出。中期单点不能代替四点 RD 曲线。|',
'|Recurrent Memory 能否实际减少码率？|GLVC 神经 Memory 尚未训练。固定符号 EMA 递归状态相对无历史省 '+fmt(recur['saving_percent'])+'%，但其均值字节高于上一片参考，不能声称 Memory 优于单片历史。|',
'|纯时序上下文收益？|固定同一整数符号的简单上一片概率参考平均减少真实总字节 '+fmt(p['saving_percent'])+'%，95% CI ['+fmt(p['ci_low'])+', '+fmt(p['ci_high'])+']%，18/18视频、独立进程符号一致。这只证明诊断模型的概率收益，不能替代 D1/D2/D3 神经模型对照。|',
'|相同质量下与 H.264 相比？|本轮未重建宽 QP H.264 曲线，未知；未用不重叠的历史曲线外推优势。|',
'|编码端是否省掉完整 Wan VAE Decoder？|本轮 latent 编码与闭环重建代码均不调用 Wan VAE Decoder；源输入为已有 DiT final latent。像素评价只在接收端解码后执行 VAE。完整流水线加速尚未测量。|',
'|当前最大瓶颈？|当前可证实的问题是基础共享模型的量化/概率梯度路径、结构与预算共同导致的 RD 不稳定；硬件模块瓶颈未 profiling，不能凭理论 tensor 大小判断。|',
'|下一阶段体系结构方向？|先稳定算法，再测 CDF/熵编码同步、条件特征融合与循环状态读写。当前这些是待验证方向，不是已测 HBM 瓶颈。|','',
'## 本轮完成范围与门禁','',
'完成 '+str(len(summary))+' 个正式模型配置，每个18条开发视频；累计 '+str(sum(s['steps'] for s in summary))+' 个优化步骤，另有100步环境smoke。包括 A0–A6量化/结构控制、A3三档LR、I3与G1宽lambda点、4个迁移对照、I3/G1各10k中期点。另完成4×18条固定符号码流。','',
'Gate 1：'+('在本轮覆盖范围内通过' if gate1 else '仍有未完整覆盖项')+'。正式模型独立解码与像素评价覆盖 '+str(len(done))+'/'+str(len(summary))+'；精确主/超符号及CDF审计覆盖 '+str(len(audit))+' 个模型、每模型18视频/90 latent切片；字节组成和重编码逐字节一致。浮点重建容差预设绝对误差2e-6，实际逐视频值见evaluation.json。','',
'Gate A / Gate 2：尚未确认通过。I3已补充7个2k lambda点（1/2/4/8/16/64/256），共享模型5个点（1/4/16/64/256）。共享模型中高lambda未形成稳定的像素RD收益；不能只保留低码率正结果。10k仅验证代表点，不声称收敛。','',
'Gate 3–5：未验收。固定符号统计实验不等同于容量和训练协议匹配的神经时序模型。没有宣布纯神经时序5%门槛、GLVC Memory收益或独立集胜过H.264。','',
'## 中期预算对照','',
'前2,000步状态完全相同：metrics/training_prefix_reproducibility.json（两模型所有状态张量最大差0）。下面是相同lambda=16的预算对照，**不是等质量节省比较**。','',
'|模型|步数|实际Bytes|Latent MSE|PSNR-Y|','|---|---:|---:|---:|---:|']
for name in ('A0_random_l16','A0_10k_l16','A3_random_l16','A3_10k_l16'):
 s=lookup[name];head.append('|'+name+'|'+str(s['steps'])+'|'+fmt(s['actual_bytes'])+'|'+fmt(s['latent_mse'])+'|'+fmt(s['psnr_y'])+'|')
head+=['','## 逐视频等质量 RD 比较','',
'以 I3 同预算2k曲线为参照；仅在逐视频至少4个非支配实测点支持的区间内，对质量与log(Bytes)线性插值。不外推。省码率为逐视频比值的平均，正值省码、负值增码；CI按视频bootstrap10,000次。覆盖不足80%的行不能代表全开发集。','',
'|G1点|质量指标|覆盖|平均省码率%|95% CI|','|---|---|---:|---:|---|']
for c in comparisons:head.append('|'+c['model']+'|'+c['metric']+'|'+str(c['coverage'])+'/18|'+fmt(c['mean_saving_percent'])+'|'+str(c['bootstrap95_ci'])+'|')
head+=['',
'新增的lambda=2/8改善了I3参考曲线覆盖，最终插值结果与早期中间快照会变化；所有中间日志保留，以上表为最终参考曲线下的统一口径。','',
'训练进程墙钟合计约 '+fmt(sum(s['training_seconds'] for s in summary)/3600)+' GPU-hours（每进程可见1张GPU×墙钟；部分评价并发，非独占GPU利用率或硬件计数器测量）。逐模型参数量、模型文件大小与峰值分配显存见summary.csv。Wan/DiT来源沿用历史清单，本轮没有重新生成数据；独立32条测试与更长T数据未构造。','',
'修正后的Hyper+Temporal固定符号对照平均省 '+fmt(hyper['saving_percent'])+'%，真实总码量包含hyper和metadata。修复前的拟合/编码输入不一致结果单独存档在fixed_symbols_pre_hyperfix，不纳入最终图表和结论。','',
'## 未执行范围及下一步','',
'50k/100k收敛、三个seed、神经共享DC Block/B1–B3、神经Memory/BPTT、D1/D2各自训练、HEM、VAE-aware像素梯度、LPIPS/DISTS、32条独立测试、T=9/17、H.264重编码与完整GPU/HBM profiling均未执行。当前阶段交付不能替代这些验收项目。继续工作应优先对共享模型中高lambda的概率/结构参数化及长期收敛做针对性修复，并重新建立稳定四点像素RD；不应根据固定符号的正结果直接宣称完整Codec达标。','',
'下面保留完整配置表、协议、原始路径和实测图。','']
new='\n'.join(head)+'\n'+body+'\n\n## 额外诊断图\n\n![Quantization](figures/quantization_controls.png)\n\n![Training](figures/training_quantization.png)\n\n![Per-video](figures/per_video_rd_saving.png)\n\n![Historical](figures/historical_rd_comparison.png)\n'
(R/'REPORT_zh.md').write_text(new);status=dict(overall_complete=False,completed_scope='E2.3a selected 2k controls and 10k diagnostics; fixed integer-symbol probability experiment',formal_models=len(summary),development_streams=sum(s['n'] for s in summary),latent_slices=frames,fixed_symbol_streams=72,gate1_pass_in_tested_scope=gate1,gate_A='not_established',gate_2='not_established',gate_3='not_run',gate_4='not_run',gate_5='not_run',generated_unix=time.time());(M/'gates.json').write_text(json.dumps(status,indent=2));(R/'completed_report.md').write_text('# 执行状态\n\n完整 E2.3 未完成。完成范围、真实结果、基础门禁与未执行项均在 REPORT_zh.md；机器可读状态见metrics/gates.json。\n\n'+json.dumps(status,indent=2)+'\n');(R/'profiling/README.md').write_text('正式体系结构profiling未执行：算法基础门禁尚未确认通过。本目录不提供伪造的HBM流量、缓存命中率或kernel统计。\n');print(json.dumps(status,indent=2))
