from pathlib import Path
import csv,statistics as s,json
d=Path('p015')
b=json.loads((d/'bits.json').read_text())
a=[json.loads((d/(k+'.json')).read_text()) for k in b]
assert len(a)==18 and all(len(r)==23 for r in a)
def mse(k):return s.mean(s.mean(r[k]) for r in a)
def amount(k):return s.mean(r[k] for r in b.values())
def bits(k,i):return s.mean(r[k][i] for r in b.values())
with (d/'frames.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['sample','probe']+list(range(17)))
    for name,r in zip(b,a):
        for k,v in r.items():w.writerow([name,k,*v])
print("""# E2.15 P0 低码率诊断

18 条开发视频，每条做 23 次扰动。每次把整个 latent 上的均方根扰动固定在 0.01。原始浮点 latent 和扰动版本均经 Wan VAE 解码，比较裁剪到 0–255 后的未取整 RGB 均方误差。每条视频用一个固定噪声种子。误差越大表示对该扰动越敏感。通道和切片从 0 编号。码率取开发集 35 KB 的冻结 V 文件，按实际编码概率估算共享载荷内的字节分布。公式为每符号负对数概率之和除以 8。表和模式图单列。

|内容|实测平均字节|占总量|
|---|---:|---:|""")
for k in ('size','header','tables','map','first','others'):
    print(f'|{k}|{amount(k):.1f}|{amount(k)/amount("size"):.2%}|')
print('\nfirst 是首片纯载荷，others 是后四片纯载荷。\n\n|通道|全片 MSE|相对均值|估算载荷 B|\n|---|---:|---:|---:|')
avg=s.mean(mse('c'+str(i)) for i in range(16))
for i in sorted(range(16),key=lambda n:-mse('c'+str(n))):
    m=mse('c'+str(i))
    print(f'|{i}|{m:.3f}|{m/avg:.2f}|{bits("channels",i):.0f}|')
print('\n|切片|全片 MSE|估算载荷 B|帧0|帧1–4|帧5–8|帧9–12|帧13–16|\n|---|---:|---:|---:|---:|---:|---:|---:|')
for i in range(5):
    k=f't{i}'
    print(f'|{i}|{mse(k):.3f}|{bits("slices",i):.0f}|'+ '|'.join(f'{s.mean(s.mean(r[k][u:v]) for r in a):.3f}' for u,v in [(0,1),(1,5),(5,9),(9,13),(13,17)])+'|')
print('\n低频 ≤0.15、高频 ≥0.4 周期/latent 格，二维径向频率。对应 MSE',round(mse('low'),3),round(mse('high'),3),'。')
print('\n|后四片模式|块占比|估算载荷 B|\n|---|---:|---:|')
for i,n in enumerate(['原值','水平','时间','时间加水平','半幅','半幅加水平']):
    print(f'|{n}|{bits("counts",i)/6240:.2%}|{bits("modes",i):.0f}|')
print('\n本轮只测局部像素敏感度。真实低码率误差可能有偏、跨通道相关。不能把 MSE 倍数直接当作比特倍数。帧图按参考、V、H.264 从左至右排列。')
