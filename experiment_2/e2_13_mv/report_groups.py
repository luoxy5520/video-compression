import csv
from pathlib import Path
from statistics import mean
from collections import Counter
root=Path(__file__).resolve().parent
d={}
for r in csv.DictReader((root/'groups.csv').open()):
    key=(r.pop('sample'),int(r['budget']))
    w=int(r.pop('width'))
    r={k:(int(v) if k!='best' else v) for k,v in r.items()}
    assert r['total']==r['inner']+r['side']
    assert w not in d.setdefault(key,{})
    d[key][w]=r
assert len(d)==90 and all(set(g)=={16,8,4,1} for g in d.values())
for g in d.values():
    assert g[16]['size']==min(g[16]['previous'],*(r['total'] for r in g.values()))
print("""# E2.13-D 通道分组与运动补偿

113Server CPU，18 条历史开发视频 × 5 档。每个文件相对自身对照计算节省率再等权平均，正值表示变小。每组连续通道共享位移和模式，分组同时改变两者。16 通道复现 E2.13-C 的 local_mv，分组数额外占 1 B。

|每组通道|平均残差流 B|平均模式和封装 B|对 16 通道节省|胜场|对 E2.13-B 节省|
|---|---:|---:|---:|---:|---:|""")
for w in (16,8,4,1):
    a=[g[w] for g in d.values()]
    s=[1-g[w]['total']/g[16]['total'] for g in d.values()]
    print(f"|{w}|{mean(r['inner'] for r in a):.1f}|{mean(r['side'] for r in a):.1f}|{mean(s):+.3%}|{sum(x>0 for x in s)}/90|{mean(1-r['total']/r['previous'] for r in a):+.3%}|")
print("""
## 按完整文件大小择短

|目标 KB|对 E2.13-B 节省|胜场|仅靠新增分组进一步缩小的次数|
|---|---:|---:|---:|""")
for k in [35000,80000,150000,220000,270000,None]:
    a=[g[16] for (_,b),g in d.items() if k==b or k is None]
    assert len(a)==(18 if k else 90)
    print(f"|{k//1000 if k else '全部'}|{mean(1-r['size']/r['previous'] for r in a):+.4%}|{sum(r['size']<r['previous'] for r in a)}/{len(a)}|{sum(r['size']<min(r['previous'],r['total']) for r in a)}|")
a=[g[16] for g in d.values()]
print('最终选择次数',dict(Counter(r['best'] for r in a)))
print('相对 E2.11 平均节省 %.4f%%。新增分组相对 B 与 16 通道择短平均再省 %.4f%%。'%(100*mean(1-r['size']/r['base'] for r in a),100*mean(1-r['size']/min(r['previous'],r['total']) for r in a)))
print("""
360 条分组流和 90 条择短流重新读取并逐元素核对量化及反量化值。按文件标识区分格式，无额外选择表。固定 4×4、±2 格、水平差分和 rANS，沿用 C 的块级估算。D5 仅比较完整文件实际字节数，未穷举块级组合。未计多次试编码时间，未训练 JEPA。服务器本目录运行 ../../.venv/bin/python groups.py 后运行 report_groups.py。""")
