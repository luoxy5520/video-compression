import csv
from statistics import mean
from pathlib import Path
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'blocks.csv').open()))
groups={}
for r in rows:
    arm=r.pop('arm')
    sample=r.pop('sample')
    r={k:int(v) for k,v in r.items()}
    assert r['inner']+r['side']==r['total']
    assert sum(r[k] for k in ('intra','temporal','moved','skip'))==1560
    groups.setdefault((sample,r['budget']),{})[arm]=r
assert len(rows)==360 and len(groups)==90 and all(len(g)==4 for g in groups.values())
print("""# E2.13-C 分块运动补偿

113Server CPU，18 条历史开发视频，每条 5 档。360 条码流均经文件解码，量化值和反量化值逐元素与 E2.11 一致。节省率按文件分别计算后等权平均，负数表示变大。表中胜场为严格小于对照。

|比较（前者相对后者）|平均节省|胜场|平均少用的残差流字节|平均新增模式字节|
|---|---:|---:|---:|---:|""")
for a,b in [('motion','zero'),('local','zero'),('local_mv','local'),('local_mv','base'),('local_mv','previous')]:
    pairs=[(g[a],g.get(b,{'total':g[a].get(b)})) for g in groups.values()]
    gains=[1-x['total']/y['total'] for x,y in pairs]
    detail='—|—' if 'side' not in pairs[0][1] else f"{mean(y['inner']-x['inner'] for x,y in pairs):.1f}|{mean(x['side']-y['side'] for x,y in pairs):.1f}"
    print(f"|{a} 对 {b}|{mean(gains):+.3%}|{sum(v>0 for v in gains)}/90|{detail}|")
print("""
|目标 KB|分块加运动相对分块无运动|分块加运动相对 E2.11|运动块比例|完全跳过预测误差的块比例|
|---|---:|---:|---:|---:|""")
for budget in sorted(set(k[1] for k in groups)):
    gs=[g for k,g in groups.items() if k[1]==budget]
    assert len(gs)==18
    vals=[mean(1-g['local_mv']['total']/g['local']['total'] for g in gs),
          mean(1-g['local_mv']['total']/g['local_mv']['base'] for g in gs)]
    vals.extend(mean(g['local_mv'][k]/1560 for g in gs) for k in ('moved','skip'))
    print('|'+str(budget//1000)+'|'+ '|'.join(f'{v:.2%}' for v in vals)+'|')
print("""
zero 固定原位置，motion 在前一切片 ±2 格按绝对误差选位移。local 按 4×4 块选直接保存、原位置差分或完全相同块复用。local_mv 加入运动候选。四组都在残差上做水平差分，用同一套 rANS 编码，模式和位移合并为索引，用 zlib 压缩并计入 8 字节封装。base 是 E2.11 实际文件，previous 是 E2.13-B 择短结果。

分块选择用三类原始残差混合直方图估算成本，运动加 5 bit。无运动组也使用该统计以控制变量。估算未模拟水平差分和实际模式压缩。完全相同块仍在稠密残差阵列中保留零值。结果只适用于当前配置。首次检查发现 Skip 索引映射错误，修正为零位移后全量重跑。

在服务器本目录依次用 ../../.venv/bin/python 运行 blocks.py、summarize_blocks.py。码流位于 block_streams/。""")
