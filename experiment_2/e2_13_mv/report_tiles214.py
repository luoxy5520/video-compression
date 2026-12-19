from pathlib import Path
import csv,statistics as s
d=Path(__file__).resolve().parent
b=list(csv.DictReader(open(d/'tiles214.csv')))
r=list(csv.DictReader(open(d/'check214.csv')))
assert len(r)==len(b)==90
for a,t in zip(r,b):
    assert all(a[k]==t[k] for k in ('sample','budget','B'))
    a['gain']=1-int(t['tile'])/int(a['B'])
    a['extra']=int(t['tile'])-float(a['block'])
print("""
## 4×4 分块的真实文件

筛选后只实现超过 2% 的分块方案。一个文件用 80 字节固定头，首片、四张实测共享表、390 字节模式图和单条 rANS 载荷。90 个文件独立读回，逐值比对量化和反量化数据。解码按时间和从左到右的顺序恢复相邻值，跨块也保留对相邻已解码值的引用。

|KB|对 B 平均节省|胜场|最差|最好|
|---|---:|---:|---:|---:|""")
for k in [0,35000,80000,150000,220000,270000]:
    g=[a['gain'] for a in r if not k or int(a['budget'])==k]
    print(f"|{k//1000 or '全体'}|{s.mean(g):+.3%}|{sum(x>0 for x in g)}/{len(g)}|{min(g):+.2%}|{max(g):+.2%}|")
print('按视频平均胜场',sum(s.mean(a['gain'] for a in r if a['sample']==n)>0 for n in set(a['sample'] for a in r)),'/18。实际减估算的平均差为',round(s.mean(a['extra'] for a in r),2),'字节，含固定头缩短 26 字节。静态样本上单独的收益仍需独立验证。')
