from statistics import mean
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
a=[{k:float(v) if k!='sample' else v for k,v in r.items()} for r in csv.DictReader(open(root/'check214.csv'))]
assert len(a)==len(set((r['sample'],r['budget']) for r in a))==90
old={(r['sample'],int(r['budget'])):r for r in csv.DictReader(open(root/'audit17.csv'))}
for r in a:
    t=old[r['sample'],r['budget']]
    assert all(r['j2_'+k]==int(t[k]) for k in ('one','scale'))
def cuts():
    for n in [0,35000,80000,150000,220000,270000]:
        yield n//1000 or '全体',[r for r in a if not n or r['budget']==n]
def gain(d,k,v):
    return mean(1-r[k]/r[v] for r in d)
print("""# E2.14 筛选与 E1.7 校准复核

正值为前者相对后者节省，按每文件等权。只分析后四切片的符号，完整大小保留原始首片和 106 字节封装，按实编码分片和已压缩概率表长度合计。J2 与 J3 各自按同一规则重新统计概率。one 仅用一张表，scale 使用各模型预测的 21 个分组。半幅是 J2 预测整数乘 0.5 后四舍六入五成双。核对 rANS 符号和原流逐元素恢复，未另封装文件。

|KB|J2 对 J3 单表|J2 对 J3 分组|半幅对 J3 单表|零值 J2 / J3|每符号熵 J2 / J3|
|---|---:|---:|---:|---:|---:|""")
for k,d in cuts():
    print(f"|{k}|{gain(d,'j2_one','j3_one'):+.2%}|{gain(d,'j2_scale','j3_scale'):+.2%}|{gain(d,'j2_half','j3_one'):+.2%}|"+' / '.join(f"{mean(r[j+'_zero'] for r in d):.2%}" for j in ('j2','j3'))+'|'+' / '.join(f"{mean(r[j+'_entropy'] for r in d):.4f}" for j in ('j2','j3'))+'|')
print("""
## 概率和实际位数

用编码器量化概率计算交叉熵，按四片合计。混合取模型与单表经验概率各半，仅估计负对数概率，不含表成本及重新量化，无实际收益保证。""")
for j in ['j2','j3']:
    print(j,'实际比预计多的平均字节',round(mean(r[j+'_actual']-r[j+'_expected'] for r in a),2),'混合相对原概率预计节省',f"{gain(a,j+'_mid',j+'_expected'):+.2%}")
print("""
## 与 B 相比的理想码长估计

后四片原值、水平、时间、时间加水平各共享一张全文件统计表，计四表压缩长度、首片、头、每决策 2 bit。切片共 4 次，通道跨后四片共 16 次，4×4 块跨通道共 1560 次。为固定候选和共享表下逐单元最优的估计，未计 rANS 终止及对齐。未计入 B 兜底，无法作为所有方法的数学上限。

|KB|切片|通道|块|
|---|---:|---:|---:|""")
for k,d in cuts():print('|'+str(k)+'|'+'|'.join(f"{gain(d,j,'B'):+.2%}" for j in ('slice','channel','block'))+'|')
ratios={(r['sample'],int(r['label'])):float(r['ratio']) for r in csv.DictReader(open(root/'metrics.csv')) if r['label'].isdigit()}
groups=dict(list(csv.reader(open(root/'folds.csv')))[1:])
for r in a:
    n=r['sample']
    tr=[v for (s,k),v in ratios.items() if k==r['budget'] and groups[n]!=groups[s]]
    r['outside']=not min(tr)<=ratios[n,r['budget']]<=max(tr)
print('\n## 同预算下的量化参数覆盖\n')
for out in (True,False):
    b=[r for r in a if r['outside']==out]
    print('超出训练范围' if out else '训练范围内',len(b),'组。J2 单表相比学习概率节省',format(mean(1-r['j2_one']/(r['header']+r['j2_actual']) for r in b),'.2%'))
print('五档预算在每折均有覆盖。这里检查的是 E2.11 ratio 参数范围，受场景和样本量影响，无法单独确认因果。')
