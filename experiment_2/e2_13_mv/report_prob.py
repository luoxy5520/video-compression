from pathlib import Path
from statistics import mean,median
import csv
d=Path(__file__).resolve().parent/'e16'
a=list(csv.DictReader(open(d/'results.csv')))
assert len(a)==len({(r['sample'],r['budget']) for r in a})==90
def gains(b,k):
    return [1-int(r['size'])/int(r[k]) for r in b]
print("""# E2.13-E1.6 条件概率直接编码

113Server CPU，18 条历史开发视频按场景六折留一，五档同折。每折 600 步，每步 12 个 16×16 局部样本。模型用上一已解码切片预测离散 Logistic 分布的中心和尺度，后四个切片直接对原始量化值做 rANS 编码。中心取整，尺度用 21 档。第一切片使用水平差分与每通道静态表。新格式含 105 字节头，已计首切片概率表。解码端预装对应权重，单模型字节数""",sorted({p.stat().st_size for p in d.glob('*.pt')}))
print("""
90 条实际码流均重新解码，量化值和反量化值逐元素一致。静态对照固定同一首切片，后四片逐片传通道概率表，独立验证符号，按 92 B 头加实际分片长度计数，未单独封装。E1.5 与 B 沿用历史文件大小。预测器、训练采样和封装不同，属于整体方法比较。正数表示文件变小，逐文件等权。

|范围|数量|对静态节省|对 E1.5 节省|对 B 节省|胜 B 次数|和 B 择短潜在节省|
|---|---:|---:|---:|---:|---:|---:|""")
for k in ['全部']+sorted({r['group'] for r in a})+sorted({r['budget'] for r in a},key=int):
    b=[r for r in a if k in ('全部',r['group'],r['budget'])]
    g=gains(b,'previous')
    print(f'|{k}|{len(b)}|'+ '|'.join(f'{mean(gains(b,v)):+.2%}' for v in ('static','rate','previous'))+f'|{sum(x>0 for x in g)}|{mean(max(x,0) for x in g):.3%}|')
for k in ('static','rate','previous'):
    print(k,'胜场',sum(x>0 for x in gains(a,k)),'按视频五档平均胜场',sum(mean(gains([r for r in a if r['sample']==s],k))>0 for s in set(r['sample'] for r in a)))
print('编解码中位秒数',*[round(median(float(r[k]) for r in a),4) for k in ('enc','dec')])
print('编码不含加载模型，解码含加载。共享 CPU 粗测。择短列为按实际长度估算，未执行部署测试。未验证跨设备浮点一致性和独立新视频。')
