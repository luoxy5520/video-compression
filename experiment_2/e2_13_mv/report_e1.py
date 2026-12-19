import csv,statistics as st
from pathlib import Path
d=Path(__file__).resolve().parent/'e1'
rows=list(csv.DictReader(open(d/'results.csv')))
assert len({(r['sample'],r['budget']) for r in rows})==len(rows)==90
print("""# E2.13-E1 轻量卷积预测

18 条历史开发视频，按提示词六折留一组，五档码率不跨折。每折独立初始化，单张 A100，600 步 AdamW，输入上一已解码切片，三层卷积预测增量。训练最小化归一化绝对误差和水平差分绝对误差。固定水平差分和 rANS，CPU 编解码，90/90 量化值及反量化值完全一致。每个文件包含 13 B 模型标识，假设解码端预装对应权重。每折权重文件大小（字节）""",sorted(set(int(r['weight']) for r in rows)))
print("""
逐文件等权平均，正数表示降低。原位预测直接复制上一切片，E2.11 和 E2.13-B 分别为旧基线和旧择短方案。胜场相对 E2.13-B。历史开发集交叉验证不能替代全新视频测试。

|范围|数量|绝对误差降低|相对原位节省|相对 E2.11 节省|相对 B 节省|胜场|与 B 择短节省|
|---|---:|---:|---:|---:|---:|---:|---:|""")
for k in ['全部']+sorted({r['group'] for r in rows})+sorted({r['budget'] for r in rows},key=int):
    a=[r for r in rows if k in ('全部',r['group'],r['budget'])]
    def gains(v,u='learned'):
        return [1-float(r[u])/float(r[v]) for r in a]
    s=gains('previous')
    print('|',k,'|',len(a),'|','|'.join(f'{st.mean(x):+.2%}' for x in [gains('mae_zero','mae_model'),gains('zero'),gains('base'),s]),'|',sum(x>0 for x in s),'|',f'{st.mean(max(0,x) for x in s):.3%}|')
print('原位胜场',sum(int(r['learned'])<int(r['zero']) for r in rows))
