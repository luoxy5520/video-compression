import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
from run_budgets import BUDGETS

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
PREV = ROOT.parent/"e2_9_lossless"
ITEMS = json.loads((PREV/"inputs.json").read_text())
NAMES = {"channel_i8":"均匀量化", "delta_all":"时间差分", "delta_x":"时间加水平"}
HIST = {"F3":"E2.3 F3", "P3_D42_low1000_P3":"E2.1 低", "P3_D42_3000_step2000":"E2.1 中"}


def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def entropy_report():
    rows = []
    for item in ITEMS:
        data = json.loads((OUT/item["sample"]/"entropy.json").read_text())
        assert len(data)==len(BUDGETS)
        for r in data:
            rows.append(dict(sample=item["sample"],budget=r["budget"],**r["lengths"],
                             zstd=r["zstd"]["bytes"],rans=r["rans"]["bytes"],
                             zstd_mode=r["zstd"]["mode"],rans_mode=r["rans"]["mode"],
                             side=r["rans"]["side"]))
    write("entropy.csv",rows)
    lines=["## 固定量化整数的预测与熵编码对照","",
           "每个预算取均匀量化生成的同一组整数，尝试原始、纯水平、时间、时间加水平、时间加垂直、时间加两方向六种变换。每个编码器按完整字节取最短，写入方式标记。rANS 按通道统计整数出现频率，概率表经 Zstd 压缩并计入总大小。两类编码器各 90 份入选文件均由独立进程恢复整数及 latent。此表预算是源文件档位，精度固定，未再次调整量化步长。","",
           "|源档 KB|时间加水平相对纯水平节省|Zstd 自选相对时间加水平节省|rANS 自选相对 Zstd 自选节省|rANS 更小|平均概率表字节|","|---|---:|---:|---:|---:|---:|"]
    for b in BUDGETS:
        a=[r for r in rows if r["budget"]==b]
        def saving(x,y):
            return mean(100*(1-r[x]/r[y]) for r in a)
        lines.append(f"|{b//1000}|{saving('zstd_delta_x','zstd_space_x'):+.2f}%|"
                     f"{saving('zstd','zstd_delta_x'):.2f}%|{saving('rans','zstd'):+.2f}%|"
                     f"{sum(r['rans']<r['zstd'] for r in a)}/18|{mean(r['side'] for r in a):.0f}|")
    for method in ("zstd","rans"):
        lines.extend(["",method+" 入选次数为 "+str(dict(Counter(r[method+"_mode"] for r in rows)))+"。"])
    return lines


def main():
    rows=[]
    for item in ITEMS:
        scene=OUT/item["sample"]
        quality=json.loads((scene/"quality.json").read_text())
        rates=json.loads((scene/"rates.json").read_text())["rows"]
        assert len(quality)==len(rates)==18
        for r in rates:
            name=r["label"]
            assert r["bytes"]<=r["budget"]
            target=item["targets"].get(name)
            rows.append(dict(sample=item["sample"],**r,**quality[name],
                             historical_y=target["psnr_y"] if target else ""))
    write("metrics.csv",rows)
    lines=["# E2.10 预测编码的多码率实测","","18 条历史开发视频，单条 832×480、17 帧。预算用十进制 KB。各文件含头部、通道尺度和数据，近等码率要求完整文件在预算的 99.5% 至 100%。所有 324 份文件均经过独立进程解码和逐元素校验。参考画面来自同一条全精度 latent 的 Wan VAE 解码。","","## 三种方法在相同预算下的画质","","按档位取三种方法都命中的视频。PSNR-Y 越高越好，LPIPS 越低越好。各列顺序均为均匀量化、时间差分、时间加水平差分。","","|预算 KB|共同覆盖|平均 PSNR-Y（dB）|平均 LPIPS|水平组合比时间差分 LPIPS 更低|","|---|---:|---|---|---:|"]
    curve=[]
    for b in BUDGETS:
        data={(r["sample"],r["method"]):r for r in rows if r["budget"]==b and r["near"] and r["label"] not in HIST}
        common=[i["sample"] for i in ITEMS if all((i["sample"],m) in data for m in NAMES)]
        if not common:
            continue
        block=[]
        for m in NAMES:
            a=[data[s,m] for s in common]
            block.append(dict(budget=b,method=m,n=len(a),**{k:mean(r[k] for r in a) for k in ("bytes","psnr_y","lpips","search_ms")}))
        curve.extend(block)
        y=" / ".join(f"{r['psnr_y']:.2f}" for r in block)
        lp=" / ".join(f"{r['lpips']:.5f}" for r in block)
        won=sum(data[s,"delta_x"]["lpips"]<data[s,"delta_all"]["lpips"] for s in common)
        lines.append(f"|{b//1000}|{len(common)}/18|{y}|{lp}|{won}/{len(common)}|")
    write("curve.csv",curve)
    lines.extend(["","## 按历史模型的逐视频文件大小直接配对","",
                  "下表用时间加水平差分，历史点沿用原始 PSNR-Y 记录。F3 为 250 步开发配置。历史模型目标大小随视频而变，不能把这些均值当成固定预算曲线上的点。","","|历史模型|覆盖|目标平均字节|本轮 PSNR-Y|历史 PSNR-Y|平均差|中位差|本轮更高|","|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name,title in HIST.items():
        a=[r for r in rows if r["label"]==name and r["near"]]
        if not a:
            lines.append(f"|{title}|0/18|—|—|—|—|—|—|")
            continue
        delta=[r["psnr_y"]-r["historical_y"] for r in a]
        lines.append(f"|{title}|{len(a)}/18|{mean(r['budget'] for r in a):.0f}|"
                     f"{mean(r['psnr_y'] for r in a):.3f}|{mean(r['historical_y'] for r in a):.3f}|"
                     f"{mean(delta):+.3f}|{median(delta):+.3f}|{sum(x>0 for x in delta)}/{len(a)}|")
    lines.extend(["",*entropy_report(),"","## 覆盖限制",""])
    for r in rows:
        if not r["near"]:
            lines.append(f"- {r['sample']} {r['label']} 实际 {r['bytes']} 字节，目标 {r['budget']} 字节。")
    lines.extend(["","限于开发集，使用逐视频搜索和自动画质指标。差分后以字节取模再逆向累加。整数范围、搜索网格和文件大小的离散性都会限制可匹配的预算。逐文件搜索用时含多次试编码，不能当成一次线上编码耗时。"])
    (OUT/"REPORT_zh.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
