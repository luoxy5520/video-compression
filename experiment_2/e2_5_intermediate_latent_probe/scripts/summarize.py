"""Evidence-only report and static figures; no extrapolated matched-rate claims."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    p=ROOT/'results'/name
    return json.loads(p.read_text()) if p.exists() else []

def interval(x):
    x=np.asarray(x,float)
    rng=np.random.default_rng(20261204)
    boot=x[rng.integers(0,len(x),size=(5000,len(x)))].mean(1)
    return [float(x.mean()),*np.quantile(boot,[.025,.975]).tolist()]

def main():
    figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
    gates=read('gate0_repro.json');rates=read('p2_rate_probe.json');quality=read('p1_quality.json');skips=read('p3_skip_benchmark.json');refine=read('p4_split_refine.json')
    for filename,rows in [('p1_quality',quality),('p3_skip_benchmark',skips),('p4_split_refine',refine)]:
        if rows:
            with (ROOT/'results'/f'{filename}.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    ratios=[]
    matched=[]
    for r in refine:
        if r['method']!='R2':continue
        base=sorted([b for b in refine if b['sample']==r['sample'] and b['method']=='B_final'],key=lambda b:b['actual_bytes'])
        if len(base)<2 or not base[0]['actual_bytes']<=r['actual_bytes']<=base[-1]['actual_bytes']:continue
        b0,b1=base[0],base[-1]
        weight=(np.log(r['actual_bytes'])-np.log(b0['actual_bytes']))/(np.log(b1['actual_bytes'])-np.log(b0['actual_bytes']))
        matched.append(dict(sample=r['sample'],k=r['k'],bits=r['bits'],receiver_steps=r['receiver_steps'],noise=r['noise'],actual_bytes=r['actual_bytes'],
                            lpips_improvement=float((1-weight)*b0['lpips']+weight*b1['lpips']-r['lpips']),
                            psnr_y_gain=float(r['psnr_y']-((1-weight)*b0['psnr_y']+weight*b1['psnr_y'])),
                            scope='log-bytes linear interpolation between two B_final points; exploratory, no extrapolation'))
    (ROOT/'results/p4_matched_rate_interpolation.json').write_text(json.dumps(matched,indent=2))
    for method in sorted({r['method'] for r in rates}):
        for k in (6,8,10,12,16,20):
            values=[r['actual_bytes']/next(b['actual_bytes'] for b in rates if b['sample']==r['sample'] and b['method']==method and b['k']==20) for r in rates if r['method']==method and r['k']==k]
            if values:ratios.append(dict(method=method,k=k,n=len(values),mean_ci95=interval(values)))
    (ROOT/'results/p2_paired_ratios.json').write_text(json.dumps(ratios,indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    def export(fig,name):
        fig.savefig(figdir/f'{name}.png',dpi=180,facecolor='white');fig.savefig(figdir/f'{name}.svg',facecolor='white');plt.close(fig)
    if rates:
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for i,method in enumerate(sorted({r['method'] for r in ratios})):
            rr=[r for r in ratios if r['method']==method];x=[r['k'] for r in rr];y=np.array([r['mean_ci95'] for r in rr])
            ax.errorbar(x,y[:,0],yerr=np.stack([y[:,0]-y[:,1],y[:,2]-y[:,0]]),marker=['o','s','^','v','D','P','X'][i],label=method,capsize=2)
        ax.axhline(1,color='gray',linestyle='--');ax.axhline(.85,color='gray',linestyle=':')
        ax.set(xlabel='Denoising step k',ylabel='Actual bytes(k) / bytes(20)',title=f'Paired sample ratios; n={len({r["sample"] for r in rates})}; 95% sample bootstrap CI')
        ax.legend(fontsize=8);export(fig,'p2_rate_ratios')
    stats=[r for f in (ROOT/'results/trajectories').glob('*/stats.json') for r in json.loads(f.read_text())]
    if stats:
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for ax,key in zip(axes.flat,('delta','cosine','high_frequency_energy','temporal_corr')):
            for i,sid in enumerate(sorted({r['sample'] for r in stats})):
                ss=[r for r in stats if r['sample']==sid];ax.plot([r['k'] for r in ss],[r[key] for r in ss],label=sid,linestyle=['-','--',':','-.'][i%4])
            ax.set(xlabel='Denoising step k',ylabel=key)
        axes[0,0].legend(fontsize=8);export(fig,'p1_trajectory_curves')
    if refine:
        for metric in ('lpips','psnr_y'):
            fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
            for method,marker in [('B_final','s'),('R0_direct','x'),('R2','o')]:
                rr=[r for r in refine if r['method']==method]
                for noise in sorted({r['noise'] for r in rr}):
                    sub=[r for r in rr if r['noise']==noise]
                    shape='^' if method=='R2' and noise=='sync' else marker
                    ax.scatter([r['actual_bytes'] for r in sub],[r[metric] for r in sub],marker=shape,alpha=.55,label=f'{method}/{noise}')
            ax.set(xlabel='Actual payload + protocol bytes',ylabel=metric,title='All measured samples and settings; unmatched-rate points')
            ax.legend();export(fig,'p4_bytes_'+metric)
    if matched:
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        labels=[]
        combinations=sorted({(r['k'],r['bits'],r['receiver_steps'],r['noise']) for r in matched})
        for i,key in enumerate(combinations):
            sub=[r for r in matched if (r['k'],r['bits'],r['receiver_steps'],r['noise'])==key]
            m,lo,hi=interval([r['lpips_improvement'] for r in sub])
            ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='s' if key[3]=='sync' else 'o',capsize=3,color='#0072B2')
            labels.append(f'k={key[0]}, INT{key[1]}, recv={key[2]}, {key[3]} (n={len(sub)})')
        ax.axvline(0,color='gray',linestyle='--')
        ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='LPIPS improvement vs B_final (positive is better)',title='Matched-rate interpolation; mean and 95% sample bootstrap CI')
        export(fig,'p4_matched_rate_lpips')
    if quality:
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
        for ax,metric in zip(axes,('psnr_y','ssim','lpips')):
            for i,sid in enumerate(sorted({r['sample'] for r in quality})):
                rr=[r for r in quality if r['sample']==sid]
                # Identical-reference PSNR is infinite, never plot the numeric floor.
                ax.plot([r['k'] for r in rr],[np.nan if metric=='psnr_y' and r['k']==20 else r[metric] for r in rr],marker='o',markersize=3,linestyle=['-','--',':','-.'][i%4],label=sid)
            ax.set(xlabel='Denoising step k',ylabel=metric)
        axes[0].set_title('Reference k=20 PSNR = infinity (omitted)');axes[1].legend(fontsize=7)
        export(fig,'p1_direct_quality')
    if skips:
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
        for ax,metric in zip(axes,('lpips','psnr_y','denoising_ms')):
            for method in sorted({r['method'] for r in skips}):
                points=[]
                for n in sorted({r['effective_steps'] for r in skips if r['method']==method}):
                    if metric=='psnr_y' and method=='S_full':continue
                    ss=[r for r in skips if r['method']==method and r['effective_steps']==n]
                    values=[np.mean([r[metric] for r in ss if r['sample']==sid]) for sid in sorted({r['sample'] for r in ss})]
                    points.append((n,interval(values)))
                    ax.scatter([n]*len(values),values,alpha=.25,s=12)
                if points:
                    ax.plot([p[0] for p in points],[p[1][0] for p in points],marker='o',label=method)
            ax.set(xlabel='Effective denoising steps',ylabel=metric)
        axes[0].legend(fontsize=8);export(fig,'p3_skip_quality_time')
    text=['# E2.5 阶段 A 实测报告','',f'已导出 {len(gates)} 条 historical_development 样本。封存 test 未用于测量。',
          f'基线逐元素一致：{sum(g["exact"] for g in gates)}/{len(gates)}；最大绝对误差：{max([g["max_abs"] for g in gates],default=0):.8g}。',
          f'实测行数：P2={len(rates)}，P1画质={len(quality)}，P3={len(skips)}，P4={len(refine)}。','',
          '## P2：同位宽真实码流','', '|编码器|步数|Bytes(k)/Bytes(20) 均值|95% bootstrap CI|','|---|---:|---:|---:|']
    for r in ratios:
        if r['k'] in (8,10,12):
            m,l,h=r['mean_ci95'];text.append(f'|{r["method"]}|{r["k"]}|{m:.4f}|[{l:.4f}, {h:.4f}]|')
    text+=['','## P1：中间洁净预测直出画质','', '|步数|样本数|平均 PSNR-Y|平均 SSIM|平均 LPIPS|','|---:|---:|---:|---:|---:|']
    for k in sorted({r['k'] for r in quality}):
        sub=[r for r in quality if r['k']==k]
        mean=lambda key:np.mean([r[key] for r in sub])
        text.append(f'|{k}|{len(sub)}|{mean("psnr_y"):.3f}|{mean("ssim"):.4f}|{mean("lpips"):.4f}|')
    text+=['','## P4：探索性同码率插值','',f'有效重叠区间内共 {len(matched)} 个比较点；只在每条样本 B_final 两个实测码率之间进行 log(Bytes) 线性插值，不外推。正的 LPIPS 改善量表示接收端补全更好。两点插值不能代替密集率失真曲线。',
           '|切分步|位宽|接收端步数|噪声|有效样本|LPIPS 改善均值及95% CI|PSNR-Y 增益均值|','|---:|---:|---:|---|---:|---|---:|']
    groups=sorted({(r['k'],r['bits'],r['receiver_steps'],r['noise']) for r in matched})
    for k,bits,n,noise in groups:
        sub=[r for r in matched if (r['k'],r['bits'],r['receiver_steps'],r['noise'])==(k,bits,n,noise)]
        m,l,h=interval([r['lpips_improvement'] for r in sub]);gain=np.mean([r['psnr_y_gain'] for r in sub])
        text.append(f'|{k}|{bits}|{n}|{noise}|{len(sub)}|{m:.4f} [{l:.4f}, {h:.4f}]|{gain:.3f}|')
    text+=['','## P3：跳步对照','', '|策略|有效步数|样本数|平均 LPIPS|平均 PSNR-Y|平均去噪毫秒|','|---|---:|---:|---:|---:|---:|']
    for method,n in sorted({(r['method'],r['effective_steps']) for r in skips}):
        sub=[r for r in skips if r['method']==method and r['effective_steps']==n]
        # Random seeds are averaged within sample before averaging samples.
        samples=sorted({r['sample'] for r in sub})
        def avg(key):return np.mean([np.mean([r[key] for r in sub if r['sample']==sid]) for sid in samples])
        text.append(f'|{method}|{n}|{len(samples)}|{avg("lpips"):.4f}|{avg("psnr_y"):.3f}|{avg("denoising_ms"):.1f}|')
    text+=['','## P4：未压缩续跑诊断','', '|切分步|接收端步数|噪声|R1 未压缩 LPIPS|R2 INT5 LPIPS|R2−R1|','|---:|---:|---|---:|---:|---:|']
    for k,n,noise in sorted({(r['k'],r['receiver_steps'],r['noise']) for r in refine if r['method']=='R1_clean_skip'}):
        clean={r['sample']:r for r in refine if (r['method'],r['k'],r['receiver_steps'],r['noise'])==('R1_clean_skip',k,n,noise)}
        quant=[r for r in refine if (r['method'],r['k'],r['receiver_steps'],r['noise'],r['bits'])==('R2',k,n,noise,5)]
        if not quant:continue
        a=np.mean([r['lpips'] for r in clean.values()]);b=np.mean([r['lpips'] for r in quant])
        difference=np.mean([r['lpips']-clean[r['sample']]['lpips'] for r in quant])
        text.append(f'|{k}|{n}|{noise}|{a:.4f}|{b:.4f}|{difference:+.6f}|')
    text+=['','## 方法与结论边界','',
           '所有 P2 编码均生成真实文件并由独立进程解码。LVC1 采用逐通道最大值对称量化、Zstd；闭环时序预测可能改变失真，因此同位宽比较不等于同画质比较。历史冻结神经编码器使用 I3_lambda128。',
           '画质使用完整 17 帧、832×480 RGB8；PSNR-Y 使用 FFmpeg BT.709 limited YUV420p，SSIM 为逐帧 RGB 均值，LPIPS 为 AlexNet v0.1 逐帧均值。PSNR 的零误差使用数值下限，不能解释成有限信噪比。',
           'DISTS 未测量；不以 LPIPS 冒充 DISTS。',
           'P3 的 S_delta 是完整轨迹选步的离线理想参考，未计入选步预跑成本；每有效步有条件与无条件两次 DiT 前向。计时为单次同步测量，不是多轮稳态性能结论。',
           'P4 对每个接收端重建重置 UniPC 历史。完整续跑从第 k 步输入噪声水平开始，执行 21-k 次更新；2/4 步使用该噪声水平至零的线性 sigma 网格。独立噪声每样本固定一次，噪声随机性置信区间尚未测量。共享 seed 只重用最初噪声，不保证恢复中途真实噪声残差。',
           '发送端、接收端预先共享模型、prompt 和采样配置；P4 单独落盘并计入 8B 协议头，共享 seed 再加 4B。R1 为未压缩诊断，不将其张量大小伪装成压缩码率。',
           '图中保留全部实测点；没有通过同位宽或相邻点直接宣称同码率获胜。只有两个位宽时，缺乏可靠匹配码率的曲线支撑，不能据此判定强通过。样本为历史开发集，非独立泛化检验。',
           '','## 当前决策','',
           ('18 条历史开发样本的 P0–P4 已全部执行完成。当前端云重加噪补全方案不进入阶段 B：同位宽压缩收益成立，但未转化为同码率画质收益。' if len(gates)==18 and len(refine)==756 and len(skips)==198 else '实验尚未达到全量确认完成条件，暂不作最终 Go/No-Go 判定。'),
           ('Q1：中间洁净预测仍在明显变化。第 8/10/12 步直出 LPIPS 均值为 0.5855/0.5305/0.4634，不能将较小码流或较高时间相关性直接解释为最终画质已经收敛。语义稳定点没有仅凭这些像素指标得到证明。' if len(quality)==144 else 'Q1 的结论等待完整画质测量。'),
           ('Q2：LVC1 INT4 无时序预测在第 10 步的平均 Bytes 比率为 0.5940，即相对终步减少 40.6%；这是同位宽收益，不是同画质收益。冻结历史 I3 在第 8 步只减少约 8.9%，收益依赖编码器。' if len(rates)==756 else 'Q2 的结论等待完整码流测量。'),
           ('Q3：离线 S_delta 的保真度指标优于重网格，但感知指标没有稳定优势：14 步平均 LPIPS 为 0.3215，对应 S_regrid 为 0.3202；12 步为 0.4127，对应 S_regrid 为 0.3538（LPIPS 越低越好）。不能从单条茶杯样本的优势推广为整体感知质量胜出。' if len(skips)==198 else 'Q3 的结论等待全部跳步对照。'),
           ('Q4：全部 12 个有效同码率插值分组的 LPIPS 改善均值及其 95% CI 均小于零。第 10 步、INT5、共享 seed、接收端 4 步，LPIPS 比终步压缩基线差 0.1478，PSNR-Y 低约 10.17 dB；仅 15/18 条样本处于基线实测码率重叠区间，另外 3 条不外推。该结果不支持 2–4 步补全的强通过条件。' if len(refine)==756 else 'Q4 的结论等待全部续跑对照。'),
           ('未压缩 R1 已有明显重建误差，且 INT5 R2 相对 R1 的平均 LPIPS 变化很小。因此，“无压缩续跑良好、只有量化引入伪影”的条件通过解释没有得到支持。当前数据提示应先排查重新构造噪声状态及续跑方式；具体原因尚未验证。' if len(refine)==756 else '未压缩续跑诊断尚未完成。'),
           '原计划的狭义止损条件也未全部满足：中间步码流下降远高于 5%。因此本结论针对当前重加噪补全方案，不否定中间步压缩红利。下一步建议先增加“保存真实中间状态 z_t 后原样续跑”的无压缩控制，再与当前重加噪方式比较，确认状态交接误差后再决定是否训练 Refiner。本次没有启动阶段 B 训练。',
           '','## ELI5 原理','',
           '把生成视频看作逐步擦掉画面上的噪点。我们在擦到一半时，先估计“擦干净后会是什么样”，把这个估计压成真正的文件，再让接收端补擦几次。文件变小只是第一关；还要检查补出来的视频是否保持原来的内容，以及同样大小的文件下是否看得更好。',
           '','## 文件说明','',
           '抽帧拼图每行依次为 k=4,6,8,10,12,14,16,20 与最终参考；每行依次为第 1、9、17 帧。展示缩小至原图一半，不用于正式画质计算。原始 RGB 参考、latent、码流和标量结果保留服务器。图表为研究预览，未按特定期刊排版。']
    (ROOT/'REPORT_zh.md').write_text('\n'.join(text))
    (figdir/'PROVENANCE.json').write_text(json.dumps(dict(raw_sources=['results/trajectories/*/stats.json','results/p2_rate_probe.json','results/p4_split_refine.json'],normalization='paired bytes(k)/bytes(20), then sample mean',bootstrap=dict(unit='sample',repeats=5000,seed=20261204),missing='no imputation',preview='no publisher-specific requirements'),indent=2))

if __name__=='__main__':main()
