"""Compare only directly matched pairs. Keep the actual bytes for excluded rows."""
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
FIXED = ("35000","80000","150000","220000","270000")
MODELS = {"F3":"E2.3 F3 250 步", "P3_D42_low1000_P3":"E2.1 低",
          "P3_D42_3000_step2000":"E2.1 中", "H264_medium_QP22":"H.264 QP22",
          "H264_medium_QP28":"H.264 QP28", "H264_medium_QP32":"H.264 QP32"}
MODES = ["channel_i8","delta_all","delta_x"]


def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (ROOT.parent/"e2_10_rd/results/metrics.csv").open() as f:
        previous={(row["sample"],row["label"]):row for row in csv.DictReader(f)}
    rows=[]
    for item in json.loads((ROOT/"inputs.json").read_text()):
        scene=OUT/item["sample"]
        scores=json.loads((scene/"quality.json").read_text())
        rates=json.loads((scene/"rates.json").read_text())
        assert set(scores)==set(FIXED)|set(MODELS)
        assert len(rates)==11
        for row in rates:
            label=row["label"]
            assert 0<row["bytes"]<=row["budget"]
            assert row["near"] == (row["bytes"]>=.995*row["budget"])
            if label in FIXED:
                assert row["budget"]==int(label)
                hist=""
            else:
                target=item["targets"][label]
                assert target["bytes"]==row["budget"]
                hist=target["psnr_y"]
            rows.append(dict(sample=item["sample"],**row,**scores[label],historical_y=hist))
    assert len({(r["sample"],r["label"]) for r in rows})==198
    write("metrics.csv",rows)
    lines=["# E2.11 自适应预测与按通道 rANS 实测","",
           "18 条历史开发视频，每条 832×480、17 帧。共 198 份真实码流，均经独立进程还原量化整数和重建 latent 并逐元素校验。以全精度原始 latent 解码画面为参考。每个目标先估算六种预测方式的概率成本，搜索量化步长，再用真实码流校准。文件包含量化尺度、预测方式和压缩后的概率表。预算按十进制 KB 计算，直接匹配要求实际文件达到目标的 99.5% 至 100%。",
           "", "## 五档文件预算","",
           "E2.10 三种 Zstd 方案和本轮 rANS 取共同匹配的视频。各档选平均 LPIPS 最低的固定 Zstd 方法，表中两项指标使用同一对照。此比较反映预测选择与熵编码的合计效果。LPIPS 越低、亮度 PSNR 越高越好。","",
           "|预算 KB|共同覆盖|Zstd 对照|Zstd LPIPS|rANS LPIPS|LPIPS 改善|PSNR-Y 增量|","|---|---:|---|---:|---:|---:|---:|"]
    names={"channel_i8":"均匀","delta_all":"时间","delta_x":"时间加水平"}
    curve=[]
    for b in FIXED:
        a=[r for r in rows if r["label"]==b and r["near"] and all(
            previous[r["sample"],m+"_"+b]["near"]=="True" for m in MODES)]
        assert a
        comparison={}
        for mode in MODES+["rans"]:
            block=a if mode=="rans" else [previous[r["sample"],mode+"_"+b] for r in a]
            comparison[mode]={k:mean(float(v[k]) for v in block) for k in ("lpips","psnr_y","bytes")}
            curve.append(dict(budget=b,method=mode,n=len(a),**comparison[mode]))
        best=min(MODES,key=lambda k:comparison[k]["lpips"])
        old,new=comparison[best],comparison["rans"]
        wins=sum(r["lpips"]<float(previous[r["sample"],best+"_"+b]["lpips"]) for r in a)
        lines.append(f"|{int(b)//1000}|{len(a)}/18|{names[best]}|{old['lpips']:.6f}|{new['lpips']:.6f}|{wins}/{len(a)}|{new['psnr_y']-old['psnr_y']:+.3f} dB|")
    write("curve.csv",curve)
    lines.extend(["","## 历史学习式模型和 H.264","","按每条视频的实际字节数配对。表内 PSNR-Y 差为本轮减历史记录，均值仅取直接匹配样本。历史模型和 x264 medium 沿用已有记录。不同配置覆盖不同视频，不应跨行比较绝对均值。","",
                  "|历史方案|覆盖|配对平均预算 B|历史 PSNR-Y|本轮 PSNR-Y|均差 dB|中位差 dB|本轮更高|","|---|---:|---:|---:|---:|---:|---:|---:|"])
    for key,title in MODELS.items():
        a=[r for r in rows if r["label"]==key and r["near"]]
        if not a:
            lines.append(f"|{title}|0/18|—|—|—|—|—|—|")
            continue
        diff=[r["psnr_y"]-r["historical_y"] for r in a]
        lines.append(f"|{title}|{len(a)}/18|{mean(r['budget'] for r in a):.0f}|"
                     f"{mean(r['historical_y'] for r in a):.3f}|{mean(r['psnr_y'] for r in a):.3f}|"
                     f"{mean(diff):+.3f}|{median(diff):+.3f}|{sum(d>0 for d in diff)}/{len(a)}|")
    lines.extend(["","## 不超过历史文件大小时的逐视频结果","",
                  "下表包括精度已到上限、文件显著小于目标的情况。只统计同时满足文件不大于对照且亮度 PSNR 更高的次数。其余视频可能存在文件更小和画质更低的取舍。","",
                  "|方案|同时满足|未匹配中同时满足|","|---|---:|---:|"])
    for key,title in MODELS.items():
        a=[r for r in rows if r["label"]==key]
        unmatched=[r for r in a if not r["near"]]
        count=lambda block:sum(r["psnr_y"]>r["historical_y"] for r in block)
        lines.append(f"|{title}|{count(a)}/18|{str(count(unmatched))+'/'+str(len(unmatched)) if unmatched else '—'}|")
    lines.extend(["","## 运行成本与覆盖范围","",
                  f"全部文件中有 {sum(r['near'] for r in rows)}/198 命中预算。CPU 搜索加编码中位数 {median(r['search_ms'] for r in rows):.1f} ms，解码中位数 {median(r['decode_ms'] for r in rows):.1f} ms。计时包含多次试编码，解码包含文件读取，均不含 VAE，属于并行运行下的单次观察。",
                  "",f"固定预算入选次数为 {dict(Counter(r['mode'] for r in rows if r['label'] in FIXED))}。使用开发集，独立泛化和长视频待测。以下文件单独列示，未计入近等码率均值。","","|视频|目标|实际字节|目标字节|步长系数|","|---|---|---:|---:|---:|"])
    for r in rows:
        if not r["near"]:
            lines.append(f"|{r['sample']}|{r['label']}|{r['bytes']}|{r['budget']}|{r['ratio']:.5f}|")
    (OUT/"REPORT_zh.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
