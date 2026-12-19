from pathlib import Path
import csv,statistics as st
root=Path(__file__).resolve().parent/'e15'
a=list(csv.DictReader(open(root/'pairs.csv')))
assert len(a)==len(set((r['sample'],r['budget']) for r in a))==90
def gain(rows,key,field='rate_bytes'):
    return [1-float(r[field])/float(r[key]) for r in rows]
print("""# E2.13-E1.5 编码位数训练对照

113Server CPU。18 条历史开发视频按提示词六折留一组，五个预算同折。两组使用相同初始种子、抽样顺序、三层卷积、AdamW 和每折 600 步。对照组优化标准化绝对误差与水平差分误差。新组将预测值限制在量化范围，对残差做水平差分，把连续符号按距离分到相邻两个整数，优化每个切片每通道的软直方图熵。训练未直接计入概率表、首切片、整数舍入及全片统计混合成本。

180 条码流逐一读取，核对量化和反量化数值。两组使用同样的水平差分、rANS、模型标识。权重预装，未摊入单片。百分比为按文件等权平均的降低幅度，正数有利，胜场相对重训对照。E1 是历史 GPU 训练，B 是 E2.13-B 择短基线。

|范围|数量|对照节省|胜场|相对历史 E1|相对原位|相对 B|绝对误差降低|
|---|---:|---:|---:|---:|---:|---:|---:|""")
for k in ['全部']+sorted({r['group'] for r in a})+sorted({r['budget'] for r in a},key=int):
    b=[r for r in a if k in ('全部',r['group'],r['budget'])]
    v=gain(b,'control_bytes')
    print(f'|{k}|{len(b)}|{st.mean(v):+.3%}|{sum(x>0 for x in v)}|'+ '|'.join(f'{st.mean(gain(b,key)):+.3%}' for key in ('e1','zero','previous'))+f"|{st.mean(gain(b,'control_mae','rate_mae')):+.3%}|")
print("""
|按文件平均|重训对照|预计位数训练|
|---|---:|---:|""")
for metric,label in [('bytes','完整文件 B'),('side','概率表含长度 B'),('mae','平均绝对误差'),('entropy','残差经验熵 bit/符号'),('zeros','残差零值占比'),('coded_entropy','实际编码符号经验熵 bit/符号'),('coded_zeros','编码符号零值占比'),('enc','编码秒'),('dec','解码秒')]:
    print('|'+label+'|'+'|'.join(f"{st.mean(float(r[t+'_'+metric]) for r in a):.6f}" for t in ['control','rate'])+'|')
for key in ('control_bytes','previous'):
    v=gain(a,key)
    print(key,'胜场',sum(x>0 for x in v),'视频胜场',sum(st.mean(gain([r for r in a if r['sample']==s],key))>0 for s in set(r['sample'] for r in a)),'中位节省',f'{st.median(v):+.3%}')
print('残差只统计后四个切片，编码符号包含首切片。计时为共享 CPU 下粗测，编码不含加载权重，解码含加载。五档重复测量，不能当作 90 个独立视频。')
