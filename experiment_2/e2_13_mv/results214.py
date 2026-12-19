import csv,math,random,statistics as st,sys
from pathlib import Path
from collections import defaultdict
out=Path('study214')
out.mkdir(exist_ok=True)
rng=random.Random(214)
def avg(a):
    return st.mean(a) if a else float('nan')
def ci(pairs):
    d=defaultdict(list)
    for g,x in pairs:d[g].append(x)
    a=[avg(v) for v in d.values()]
    if len(a)<2:return '—'
    boots=sorted(avg(rng.choices(a,k=len(a))) for i in range(2000))
    return f'{avg(a):+.4f} [{boots[49]:+.4f}, {boots[1949]:+.4f}]'
def rate(x,y):
    points=[]
    for b,q in sorted(x):
        if not points or points[-1][1]<q: points.append((b,q))
    for (b,q),(c,r) in zip(points,points[1:]):
        if q<=y<=r:return math.exp(math.log(b)+(y-q)/(r-q)*math.log(c/b))
def analyze(split):
    a=list(csv.DictReader(open(out/(split+'.csv'))))
    data=defaultdict(dict)
    for r in a:
        for k in ['budget','bytes','raw','fallback','refbytes','psnr','lpips']:
            if r[k]:r[k]=float(r[k])
        data[r['sample'],r['budget']][r['codec']]=r
    assert len(a)==4*len(data)==(360 if split=='dev' else 480)
    print('##',{'dev':'历史开发集','test':'冻结后独立测试集'}[split])
    print('\n同一份 B 量化数据，按文件等权。V 为 2×2 新版，V 回退利用现有四字节标识区分格式。\n')
    print('|目标 KB|V 节省|回退后节省|直接更小|回退或平局|')
    print('|---|---:|---:|---:|---:|')
    for b in [35000,80000,150000,220000,270000,0]:
        v=[d['V'] for (name,budget),d in data.items() if not b or b==budget]
        w=sum(r['raw']<r['refbytes'] for r in v)
        print(f"|{int(b/1000) or '合计'}|{avg([1-r['raw']/r['refbytes'] for r in v]):.3%}|{avg([1-r['fallback']/r['refbytes'] for r in v]):.3%}|{w}/{len(v)}|{len(v)-w}|")
    print('\n实际大小差不超过较大文件的 0.5% 且均在预算内。差值为前者减后者，亮度 PSNR 正值、LPIPS 负值有利。每个预算一行，未匹配点不进入均值。\n')
    print('|比较|KB|匹配|亮度差 dB|LPIPS 差|两项均优|')
    print('|---|---:|---:|---:|---:|---:|')
    for u,v in ['TB','VB','TH','VH','BH']:
        for b in [35000,80000,150000,220000,270000,0]:
            pool=[(d[u],d[v]) for (_,k),d in data.items() if k==b or not b]
            pairs=[(x,y) for x,y in pool if min(x['bytes'],y['bytes'])>=.995*max(x['bytes'],y['bytes']) and max(x['bytes'],y['bytes'])<=x['budget']]
            dx=[x['psnr']-y['psnr'] for x,y in pairs]
            dy=[x['lpips']-y['lpips'] for x,y in pairs]
            print(f"|{u}−{v}|{int(b/1000) or '合计'}|{len(dx)}/{len(pool)}|{avg(dx):+.3f}|{avg(dy):+.5f}|{sum(i>0 and j<0 for i,j in zip(dx,dy))}|")
    print('\n按提示词等权汇总。括号中为对提示词有放回抽样 2000 次得到的描述性 95% 区间，样本少时不稳定。\n')
    for u,v in ['TB','VB','VH']:
        pairs=[(d[u],d[v]) for d in data.values() if min(d[u]['bytes'],d[v]['bytes'])>=.995*max(d[u]['bytes'],d[v]['bytes']) and max(d[u]['bytes'],d[v]['bytes'])<=d[u]['budget']]
        for key in ['psnr','lpips']:
            print('-',u+'−'+v,key,ci([(x['group'],x[key]-y[key]) for x,y in pairs]))
    print('\n同质量省码率估计。逐视频去除被支配点，在共同质量区间中点按对数字节插值，无外推。每条视频等权，与实测配对分开。\n')
    for u,v in ['TB','VB','VH']:
        for key in ['psnr','lpips']:
            vals=[]
            for sample in sorted(set(k[0] for k in data)):
                x,y=[[(d[c]['bytes'],d[c][key]*(1 if key=='psnr' else -1)) for (k,b),d in data.items() if k==sample] for c in (u,v)]
                lo=max(min(q for b,q in z) for z in [x,y]);hi=min(max(q for b,q in z) for z in [x,y])
                if lo>=hi:continue
                a1,a2=rate(x,(lo+hi)/2),rate(y,(lo+hi)/2)
                if a1 and a2: vals.append(1-a1/a2)
            print('-',u+' 对 '+v,key,len(vals),'条',f'{avg(vals):+.2%}')
for split in sys.argv[1:]:analyze(split)
