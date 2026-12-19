import csv
from statistics import mean
from pathlib import Path
root=Path(__file__).resolve().parent
a=list(csv.DictReader((root/'e17_result.txt').read_text().splitlines()[1:]))
b=list(csv.DictReader(open(root/'audit17.csv')))
assert len(a)==len(b)==len({(r['sample'],r['budget']) for r in a})==90
for r,t in zip(a,b):
    assert all(r[k]==t[k] for k in ['sample','budget','J2'])
    r.update(t)
    r['best']=min(int(r[k]) for k in ('J1','J2','J3','B'))
    r['joint']=min(int(r[k]) for k in ('scale','B'))
def gain(r,k,v): return 1-int(r[k])/int(r[v])
def avg(d,k,v): return mean(gain(r,k,v) for r in d)
print("""# E1.7 复核与概率表对照

18 条历史开发视频，每条 5 档。逐文件计算相对节省率，再等权平均。正值表示更小。B 是 E2.13-B，J0 为 E1.5。J1 和 J2 都使用固定的 E1.5 时间预测器，J2 多了水平差分，概率网络各自训练。J3 对原值做水平差分，仍用前一切片估计概率。模型权重预装。

|方案|对照|平均节省|更小文件|五档平均更小的视频|
|---|---|---:|---:|---:|""")
for k,v in [('J2','J1'),('J2','J3'),('J2','J0'),('J3','B'),('best','B'),('one','J2'),('channel','J2'),('scale','J2'),('scale','one'),('scale','channel'),('channel','J0'),('scale','J0'),('scale','B'),('joint','B')]:
    print(f"|{k}|{v}|{avg(a,k,v):+.3%}|{sum(gain(r,k,v)>0 for r in a)}/90|{sum(avg([r for r in a if r['sample']==s],k,v)>0 for s in set(r['sample'] for r in a))}/18|")
print("""
将 J2 后四片相同的符号用三种实测频率表重新编码。one 用一张表，channel 按 16 个通道分表，scale 按网络预测的 21 档波动大小分表。每个文件用四片合并统计，计入压缩表及长度，首片与 106 字节头沿用 J2 长度。三组均核对符号，表由编码端生成并传输，接收端能从已还原的历史切片得到分组。文件总长按各部分真实长度相加，未封装新格式或做跨设备验证。best 是 B 与 J1–J3 事后择短，joint 是 B 与 scale 事后择短，未另计选择开销。

|预算或场景|J2 对 J3|scale 对 J2|scale 对 channel|scale 对 B|
|---|---:|---:|---:|---:|""")
for t in sorted(set(r['budget'] for r in a),key=int)+sorted(set(r['group'] for r in a)):
    d=[r for r in a if t in (r['budget'],r['group'])]
    print('|'+t+'|'+'|'.join(f'{avg(d,k,v):+.2%}' for k,v in [('J2','J3'),('scale','J2'),('scale','channel'),('scale','B')])+'|')
