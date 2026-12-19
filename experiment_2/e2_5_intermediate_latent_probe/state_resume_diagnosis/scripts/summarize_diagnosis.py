"""Paired contrasts, interactions, bootstrap CIs and actual-byte comparisons."""
from collections import defaultdict
import csv
from itertools import combinations
import json
import hashlib
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import time
from attribution import shapley_contrasts

ROOT=Path(__file__).resolve().parents[1]

def figures(rows,rates,decomp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=ROOT/'figures';output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    ks=sorted({r['k'] for r in rows})
    def export(fig,name):
        fig.savefig(output/f'{name}.png',dpi=180,facecolor='white')
        fig.savefig(output/f'{name}.svg',facecolor='white');plt.close(fig)
    fig,axes=plt.subplots(1,len(ks),figsize=(6*len(ks),4),layout='constrained',squeeze=False,sharey=True)
    arms=[('true','keep'),('true','reset'),('sync','reset'),('sync','keep')]
    for ax,k in zip(axes[0],ks):
        for i,(state,hist) in enumerate(arms):
            values=[r['lpips'] for r in rows if (r['k'],r['state'],r['history'],r['grid'])==(k,state,hist,'tail')]
            m,lo,hi=interval(values)
            ax.scatter([i]*len(values),values,color='gray',s=12,alpha=.35)
            ax.errorbar(i,m,yerr=[[m-lo],[hi-m]],fmt='s',capsize=4,color='#0072B2')
        ax.set(xticks=range(4),xticklabels=[f'{s}\n{h}' for s,h in arms],ylabel='LPIPS to original final video',title=f'k={k}; n={len(values)}; original remaining grid\nMean and 95% sample bootstrap CI')
        ax.set_ylim(bottom=0)
    export(fig,'tail_state_history')
    fig,axes=plt.subplots(1,len(ks),figsize=(6*len(ks),4),layout='constrained',squeeze=False,sharey=True)
    for ax,k in zip(axes[0],ks):
        for field,label,marker in [('clean_bytes','clean','o'),('true_z_bytes','true z','s'),('joint_bytes','clean+seed+correction','^')]:
            means=[];low=[];high=[]
            for bits in (4,5,6):
                values=[r[field]/r['final_bytes'] for r in rates if (r['k'],r['bits'])==(k,bits)]
                m,lo,hi=interval(values);means.append(m);low.append(m-lo);high.append(hi-m)
            ax.errorbar([4,5,6],means,yerr=[low,high],marker=marker,capsize=3,label=label)
        ax.axhline(1,color='gray',linestyle='--')
        ax.set(xlabel='Quantization bits (lossy)',ylabel='Actual bytes / same-bit final bytes',title=f'k={k}; n={len(values)}; history bytes excluded here')
        ax.legend(fontsize=8)
    export(fig,'actual_rate_ratios')
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    labels=[];i=0
    for k in ks:
        for factor in ('state','history'):
            values=[r['contributions'][factor] for r in decomp if (r['k'],r['grid'],r['metric'])==(k,'tail','lpips')]
            m,lo,hi=interval(values)
            ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='s',capsize=4,color='#0072B2')
            labels.append(f'k={k}: {factor} (n={len(values)})');i+=1
    ax.axvline(0,color='gray',linestyle='--')
    ax.set(yticks=range(i),yticklabels=labels,xlabel='Order-averaged LPIPS contrast; mean and 95% sample bootstrap CI',title='State/history allocation; interactions split symmetrically')
    export(fig,'tail_attribution')
    (output/'PROVENANCE.json').write_text(json.dumps(dict(sources=['results/arms.json','results/attribution.json','results/rate_comparison.json'],bootstrap=dict(unit='video sample',repeats=5000,seed=20261206),rate_reference='same-bit final stream, history omitted from rate plot and reported separately',matplotlib=matplotlib.__version__),indent=2))

def interval(values):
    rng=random.Random(20261206);n=len(values)
    bootstrap=sorted(st.mean(rng.choices(values,k=n)) for _ in range(5000))
    return st.mean(values),bootstrap[124],bootstrap[4874]

def powerset(factors):
    return [frozenset(s) for n in range(len(factors)+1) for s in combinations(factors,n)]

def main():
    rows=[];rate_rows=[];decomposition=[];interactions=[]
    for marker in sorted((ROOT/'results/samples').glob('*/k*/complete.json')):
        folder=marker.parent;meta=json.loads(marker.read_text());sid=meta['sample'];k=meta['k']
        arms={}
        for state in ('true','sync'):
            for hist in ('keep','reset'):
                for grid in ('tail','2','4'):
                    r=json.loads((folder/f'{state}_{hist}_{grid}.json').read_text())
                    arms[state,hist,grid]=r;rows.append(r)
        for metric in ('lpips','latent_mse'):
            for grid in ('tail','2','4'):
                factors=('state','history') if grid=='tail' else ('state','history','grid')
                values={s:arms['sync' if 'state' in s else 'true','reset' if 'history' in s else 'keep',grid if 'grid' in s else 'tail'][metric] for s in powerset(factors)}
                result=shapley_contrasts(values,factors)
                a=arms['true','keep','tail'][metric];b=arms['true','reset','tail'][metric]
                d=arms['sync','reset','tail'][metric];endpoint=arms['sync','reset',grid][metric]
                result['ordered_history_state_grid']=dict(history=b-a,state=d-b,grid=endpoint-d)
                decomposition.append(dict(sample=sid,k=k,grid=grid,metric=metric,**result))
            a=arms['true','keep','tail'][metric];b=arms['true','reset','tail'][metric]
            c=arms['sync','keep','tail'][metric];d=arms['sync','reset','tail'][metric]
            interactions.append(dict(sample=sid,k=k,metric=metric,history_first=b-a,state_after_reset=d-b,
                                     state_first=c-a,history_after_sync=d-c,interaction=d-b-c+a))
        rates=json.loads((folder/'streams/rates.json').read_text())
        byname={(r['name'],r['bits']):r for r in rates['marginal']}
        for bits in (0,4,5,6):
            joint=next(r for r in rates['joint'] if r['bits']==bits)
            final=byname['final',bits]['bytes'];zt=byname['true_z',bits]['bytes']
            rate_rows.append(dict(sample=sid,k=k,bits=bits,final_bytes=final,true_z_bytes=zt,
                                  true_z_ratio=zt/final,clean_bytes=byname['clean',bits]['bytes'],
                                  joint_bytes=joint['bytes'],joint_ratio=joint['bytes']/final,
                                  history_bytes=rates['history_bytes'],true_z_keep_history_bytes=zt+rates['history_bytes'],
                                  joint_keep_history_bytes=joint['with_preserved_history_bytes'],
                                  joint_state_mse=joint['state_mse'],joint_max_abs=joint['state_max_abs'],joint_exact=joint['exact'],
                                  initial_noise_lossless_ratio=byname['initial_noise',0]['bytes']/byname['initial_noise',0]['raw_bytes'],
                                  true_z_lossless_ratio=byname['true_z',0]['bytes']/byname['true_z',0]['raw_bytes'],
                                  epsilon_seed_nmse=rates['epsilon_seed_nmse'],z_sync_nmse=rates['z_sync_nmse']))
    if not rows:raise RuntimeError('No completed sample/split blocks to summarize')
    for name,data in [('arms',rows),('attribution',decomposition),('interactions',interactions),('rate_comparison',rate_rows)]:
        (ROOT/'results'/f'{name}.json').write_text(json.dumps(data,indent=2))
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (ROOT/'results/arms.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    samples=sorted({r['sample'] for r in rows});ks=sorted({r['k'] for r in rows})
    text=['# 真实中间状态续跑诊断 D1','',f'已完成 {len(samples)} 条历史开发样本、切分步 {ks}，共 {len(rows)} 个未量化续跑配置。原 E2.5 结果只读。',
          ('18 条样本 × 2 个切分步 × 12 个配置全部完成。' if len(samples)==18 and len(rows)==432 else '这是阶段性结果；尚未完成全部 18 条样本、两个切分步，不作最终归因结论。'),
          'true 为捕获的真实含噪状态，sync 为原 R1 按共享初始 seed 重加噪的状态；keep 为保留原 UniPC 历史，reset 为清空并重新预热历史。tail 为原采样轨迹的完整剩余网格。',
          '','## 三路原剩余网格对照','', '|k|状态|UniPC 历史|样本数|平均 LPIPS|平均 latent MSE|','|---:|---|---|---:|---:|---:|']
    for k in ks:
        for state,hist in (('true','keep'),('true','reset'),('sync','reset'),('sync','keep')):
            sub=[r for r in rows if (r['k'],r['state'],r['history'],r['grid'])==(k,state,hist,'tail')]
            text.append(f'|{k}|{state}|{hist}|{len(sub)}|{st.mean(r["lpips"] for r in sub):.6f}|{st.mean(r["latent_mse"] for r in sub):.8g}|')
    gates=[r for r in rows if (r['state'],r['history'],r['grid'])==('true','keep','tail')]
    old=[r for r in rows if 'original_r1_lpips_abs_difference' in r]
    text+=['',f'原状态+原历史+原网格逐元素复现：{sum(r["latent_exact"] for r in gates)}/{len(gates)}。原 R1 的 LPIPS 最大复现差：{max(r["original_r1_lpips_abs_difference"] for r in old):.8g}。',
           '','## 原 R1 全剩余步误差的对称归因','',
           '原 0.1956 对应 k=10、全剩余 11 步，不包含改成 2/4 步的误差。下面将状态错配与历史重置按两种干预顺序平均分配交互作用。数值为同一误差指标的配对增量，可为负，不是物理误差能量或唯一因果百分比。',
           '','|k|因素|LPIPS 增量均值|95% 样本 bootstrap CI|','|---:|---|---:|---|']
    for k in ks:
        sub=[r for r in decomposition if r['k']==k and r['grid']=='tail' and r['metric']=='lpips']
        for factor in ('state','history'):
            mean,lo,hi=interval([r['contributions'][factor] for r in sub])
            text.append(f'|{k}|{factor}|{mean:.6f}|[{lo:.6f}, {hi:.6f}]|')
    text+=['','## 历史与状态交互及归因顺序','', '|k|先重置历史|再替换状态|先替换状态|再重置历史|交互项|','|---:|---:|---:|---:|---:|---:|']
    for k in ks:
        sub=[r for r in interactions if r['k']==k and r['metric']=='lpips']
        text.append('|'+str(k)+'|'+ '|'.join(f'{st.mean(r[key] for r in sub):.6f}' for key in ('history_first','state_after_reset','state_first','history_after_sync','interaction'))+'|')
    text+=['','## 2/4 步的三因素归因','', '对 state/history/grid 的全部 6 种干预顺序取平均。每行三个贡献之和严格等于该少步 R1 的 LPIPS 减去原状态原历史全网格的 LPIPS。',
           '','|k|接收端步数|状态贡献|历史贡献|网格贡献|最终 LPIPS|','|---:|---:|---:|---:|---:|---:|']
    for k in ks:
        for grid in ('2','4'):
            sub=[r for r in decomposition if (r['k'],r['grid'],r['metric'])==(k,grid,'lpips')]
            means=[st.mean(r['contributions'][factor] for r in sub) for factor in ('state','history','grid')]
            text.append(f'|{k}|{grid}|'+ '|'.join(f'{v:.6f}' for v in means)+f'|{st.mean(r["endpoint"] for r in sub):.6f}|')
    text+=['','### 按原 R1 执行链的有序增量','', '顺序固定为先清空历史，再替换真实状态，最后改用短网格。此处“网格增量”直接等于少步 R1 减去全剩余步 R1，与上表对所有顺序平均的贡献不同。',
           '','|k|步数|历史重置增量|状态错配增量|短网格增量|','|---:|---:|---:|---:|---:|']
    for k in ks:
        for grid in ('tail','2','4'):
            sub=[r for r in decomposition if (r['k'],r['grid'],r['metric'])==(k,grid,'lpips')]
            values=[st.mean(r['ordered_history_state_grid'][key] for r in sub) for key in ('history','state','grid')]
            text.append(f'|{k}|{grid}|'+ '|'.join(f'{v:.6f}' for v in values)+'|')
    text+=['','## 实际码流与共享 seed 条件下的补偿','',
           '下表是逐样本 Bytes 比率的平均值，同列分母为同位宽 final latent。bits=0 表示 FP32 无损 LVC1+Zstd；bits=4/5/6 为有损量化。joint 包含 clean+delta_z 两条实际码流和落盘协议头（含 4B seed）。历史列为保留 UniPC 所需历史的实际打包字节；这项开销不能省略。',
           '','|k|bits|clean / final|真实 z / final|clean+seed+补偿 / final|平均历史字节|补偿回加的平均状态 MSE|','|---:|---:|---:|---:|---:|---:|---:|']
    for k in ks:
        for bits in (0,4,5,6):
            sub=[r for r in rate_rows if (r['k'],r['bits'])==(k,bits)]
            avg=lambda key:st.mean(r[key] for r in sub)
            clean_ratio=st.mean(r['clean_bytes']/r['final_bytes'] for r in sub)
            text.append(f'|{k}|{bits}|{clean_ratio:.4f}|{avg("true_z_ratio"):.4f}|{avg("joint_ratio"):.4f}|{avg("history_bytes"):.0f}|{avg("joint_state_mse"):.8g}|')
    text+=['','### FP32 无损压缩与原始字节的比率','',
           '仅比较不量化的 LVC1+Zstd 完整文件与原始 FP32 张量字节。数值越接近 1，当前无损编码器越难压缩；它不等于理论最小熵。',
           '','|k|真实 z 无损文件 / 原始字节|初始噪声无损文件 / 原始字节|共享 seed 重加噪的状态 NMSE|','|---:|---:|---:|---:|']
    for k in ks:
        sub=[r for r in rate_rows if r['k']==k and r['bits']==0]
        text.append(f'|{k}|{st.mean(r["true_z_lossless_ratio"] for r in sub):.4f}|{st.mean(r["initial_noise_lossless_ratio"] for r in sub):.4f}|{st.mean(r["z_sync_nmse"] for r in sub):.8g}|')
    text+=['','### 原样交接并保留历史的完整无损开销','',
           '下面将状态流与历史包一起计入，并以同样无损编码的最终 latent 作分母，避免将“无损交接”与“有损终步编码”直接混比。历史包的数值张量已由独立进程解码核验。模型、prompt 和原 20 步调度器配置按实验假设预先共享。',
           '','|k|真实 z 无损平均 Bytes|历史包平均 Bytes|交接总平均 Bytes|总 Bytes / 无损 final 均值比|','|---:|---:|---:|---:|---:|']
    for k in ks:
        sub=[r for r in rate_rows if r['k']==k and r['bits']==0]
        text.append(f'|{k}|{st.mean(r["true_z_bytes"] for r in sub):.0f}|{st.mean(r["history_bytes"] for r in sub):.0f}|{st.mean(r["true_z_keep_history_bytes"] for r in sub):.0f}|{st.mean(r["true_z_keep_history_bytes"]/r["final_bytes"] for r in sub):.4f}|')
    if len(samples)==18 and len(rows)==432:
        tail=[r for r in decomposition if (r['k'],r['grid'],r['metric'])==(10,'tail','lpips')]
        h=st.mean(r['ordered_history_state_grid']['history'] for r in tail)
        noise=st.mean(r['ordered_history_state_grid']['state'] for r in tail)
        endpoint=st.mean(r['endpoint'] for r in tail)
        sub=[r for r in rate_rows if r['k']==10 and r['bits']==4]
        true_ratio=st.mean(r['true_z_ratio'] for r in sub);joint_ratio=st.mean(r['joint_ratio'] for r in sub)
        exact=[r for r in rate_rows if r['k']==10 and r['bits']==0]
        exact_ratio=st.mean(r['true_z_keep_history_bytes']/r['final_bytes'] for r in exact)
        text+=['','## 全量结论','',
               f'k=10 的原 R1（11 步）平均 LPIPS 已复现为 {endpoint:.6f}。按“先清空历史、再替换真实状态”的固定顺序，其增量为历史 {h:.6f} + 状态/噪声残差错配 {noise:.6f}；本项没有短网格分量。交互项及另一种顺序见上表，这些不是唯一的物理百分比。']
        for grid in ('2','4'):
            ss=[r for r in decomposition if (r['k'],r['grid'],r['metric'])==(10,grid,'lpips')]
            extra=st.mean(r['ordered_history_state_grid']['grid'] for r in ss)
            text.append(f'将接收端改为 {grid} 步后，平均 LPIPS 为 {st.mean(r["endpoint"] for r in ss):.6f}，相对原 11 步 R1 的网格增量为 {extra:+.6f}。')
        text+=[f'同位宽 INT4 下，k=10 的真实 z 码流为终步的 {true_ratio:.4f} 倍，共享 seed 后 clean+状态补偿的实际码流为 {joint_ratio:.4f} 倍。'
               +(' 这两种已测表示均未保留原 P2 的同位宽省码收益。' if min(true_ratio,joint_ratio)>1 else ' 尚需分别评估这些表示是否保留同质量下的码率收益。'),
               f'真正无损交接 z 并保留历史时，总包大小平均为无损 final 基线的 {exact_ratio:.4f} 倍。这个数值属于本次已实现的编码器和协议，不是理论最优下界。']
    text+=['','## 结论边界','',
           '错误的含噪状态与被清空的多步求解历史不是同一个干预。保留旧历史、替换当前状态的分支是诊断性反事实，可能不自洽；不能将其当作部署质量上限。',
           '高边际熵不等于已知初始 seed 后的补充信息也同样高熵。必须分别看真实 z 的流、可再生初始噪声、补偿流和历史成本。FP32 两个差值相加不保证逐位恢复，joint 的实际回加误差已单列；不能称为无损交接。',
           '若模型、prompt、seed、调度器及数值执行条件完全共享，接收端还可以重跑前缀以重建真实状态和历史；代价是额外 DiT 计算。这里要解决的是有限接收端计算预算下的传输—计算折衷，不能把边际高熵说成使用全部已知信息后仍不可编码的证明。',
           '本次补偿候选仅测试 clean 与 delta_z 使用相同位宽，不是最优联合位宽分配或条件熵模型。Bootstrap 以本历史开发集的视频样本为单位，不包含新 prompt 类别的泛化不确定性。',
           '同位宽码流比率不是同画质结论。量化状态和补偿的表中只报告真实文件大小与状态误差，未将其后续画质伪装为已经测量；本次续跑矩阵使用未量化状态。',
           '这组实验可确定当前干预下的状态/历史/网格贡献，不能证明任何编码器的理论最小熵，也不能从单一编码器证明“所有压缩方法都必然失去红利”。未训练模型，未触碰封存 test。GPU 与其他卡的任务并存，因此不报告正式加速比。',
           '','## ELI5','',
           '像在解一道分多步的题：真实中间状态是做到一半的草稿，UniPC 历史是前几步的计算记录。原样接着做应得到原答案；只清空记录能测出忘记步骤的影响；用估计草稿替换真实草稿能测出交接错配；再缩短后续步骤，才是在测少步的影响。']
    text+=['','## 图表','', '![原剩余网格三路及交互对照](figures/tail_state_history.png)',
           '![同位宽实际码流比率](figures/actual_rate_ratios.png)',
           '![状态与历史的对称归因](figures/tail_attribution.png)']
    (ROOT/'REPORT_zh.md').write_text('\n'.join(text))
    figures(rows,rate_rows,decomposition)
    command=[sys.executable,str(Path(__file__).with_name('audit_results.py'))]
    if len(samples)==18 and len(rows)==432:command.append('--require-complete')
    subprocess.run(command,check=True)
    (ROOT/'results/report_generation.json').write_text(json.dumps(dict(time=time.time(),generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='CPU postprocessing; numerical measurement metadata retained in run_metadata.json'),indent=2))
    print(f'D1 report written: samples={len(samples)}, arms={len(rows)}')

if __name__=='__main__':main()
