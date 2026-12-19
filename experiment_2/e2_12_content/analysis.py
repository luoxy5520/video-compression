"""Per-clip historical H.264 audit and matched-budget content diagnostics."""
from pathlib import Path
from statistics import mean, median
import csv
import json
import math

ROOT=Path(__file__).resolve().parent
E2=ROOT.parent
OUT=ROOT/"results"
NAMES=["茶杯","骑车人","玩具车","节拍器","滑板者","市场横移"]
FEATURES={"frame_change":"帧间亮度变化","texture":"空间亮度梯度","latent_t":"时间相关性",
          "latent_x":"水平相关性","latent_y":"垂直相关性","latent_dt":"时间绝对差","latent_dx":"水平绝对差"}


def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ranks(values):
    ordered=sorted(values)
    return [ordered.index(v)+(ordered.count(v)-1)/2 for v in values]


def rho(rows, name, key):
    def centered(column):
        a=ranks([r[column] for r in rows])
        return [v-mean(a) for v in a]
    x,y=centered(name),centered(key)
    return sum(a*b for a,b in zip(x,y))/math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))


def interpolate(points, size):
    for (x,y),(u,v) in zip(points,points[1:]):
        if x<=size<=u:
            return y+(v-y)*math.log(size/x)/math.log(u/x)
    return None


def main():
    pool=json.loads((E2/"training_diagnosis/results/development_pool/rows.json").read_text())
    roster=list(csv.DictReader((E2/"e2_7_compute_compression/development_roster.csv").open()))
    metrics={(r["sample"],r["label"]):r for r in csv.DictReader((E2/"e2_11_rans/results/metrics.csv").open())}
    items={r["sample"]:r for r in json.loads((E2/"e2_11_rans/inputs.json").read_text())}
    details, interpolated, clips=[],[],[]
    for entry in roster:
        s=entry["sample"]
        measured=json.loads((OUT/(s+".json")).read_text())
        group=NAMES[int(entry["prompt_cluster"])-1]
        clip=dict(sample=s,group=group,**measured["features"])
        for key,h in measured["h264"].items():
            m=metrics[s,key]
            assert abs(h["historical_difference"])<1e-5
            row=dict(sample=s,group=group,qp=int(key[-2:]),near=m["near"]=="True",
                     h_bytes=int(m["budget"]),r_bytes=int(m["bytes"]),h_y=h["y_native"],
                     r_y=float(m["psnr_y"]),h_lpips=h["lpips"],r_lpips=float(m["lpips"]),
                     delta_y=float(m["psnr_y"])-h["y_native"],delta_lpips=float(m["lpips"])-h["lpips"])
            assert row["h_bytes"]>=row["r_bytes"]
            details.append(row)
            if row["qp"]==32:
                clip.update(qp32_bytes=row["h_bytes"],qp32_y=row["delta_y"],qp32_lp=row["delta_lpips"])
        points=sorted((r["actual_bytes"],r["psnr_y"]) for r in pool
                      if r["video"]==items[s]["path"] and r["method"].startswith("H264_medium"))
        assert len(points)==7
        for budget in (35000,80000,150000,220000,270000):
            m=metrics[s,str(budget)]
            if m["near"]!="True":
                continue
            estimate=interpolate(points,int(m["bytes"]))
            if estimate is None:
                continue
            delta=float(m["psnr_y"])-estimate
            interpolated.append(dict(sample=s,group=group,budget=budget,bytes=int(m["bytes"]),
                                     h264_estimated_y=estimate,rans_y=float(m["psnr_y"]),delta_y=delta))
            if budget==80000:
                clip["fixed80_y"]=delta
        clips.append(clip)
    assert len(details)==54 and len(clips)==18 and all("fixed80_y" in c for c in clips)
    write("direct.csv",details)
    write("features.csv",clips)
    write("interpolated.csv",interpolated)
    lines=["# E2.12 内容特征与 H.264 对照","",
           "18 条历史开发视频来自六组提示词，组名按提示词简写。复核 54 个 x264 medium 文件的大小和 SHA-256，重新解码后以全精度 latent 的 Wan VAE 输出为共同参考。原生亮度 PSNR 与历史值差小于 0.00001 dB。LPIPS 采用相同的 AlexNet 评估器，H.264 从 BT.709 有限范围 YUV 转成 RGB。rANS 沿用 E2.11 实测。","",
           "## 直接配对","",
           "ΔY 为 rANS 减 H.264 的亮度 PSNR，正值有利。ΔLPIPS 为 rANS 减 H.264，负值有利。直接匹配要求文件不超过 H.264 且差距至多 0.5%。","",
           "|QP|范围|数量|平均 ΔY（dB）|平均 ΔLPIPS|亮度胜|LPIPS 胜|两项都胜|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for qp in (22,28,32):
        for near in (True,False):
            a=[r for r in details if r["qp"]==qp and r["near"]==near]
            if not a:
                continue
            lines.append(f"|{qp}|{'近等码率' if near else '预算未用满'}|{len(a)}|{mean(r['delta_y'] for r in a):+.2f}|"
                         f"{mean(r['delta_lpips'] for r in a):+.5f}|{sum(r['delta_y']>0 for r in a)}|"
                         f"{sum(r['delta_lpips']<0 for r in a)}|{sum(r['delta_y']>0 and r['delta_lpips']<0 for r in a)}|")
    lines.extend(["","## 哪些内容更占优","",
                  "QP32 是三档中唯一 18 条全匹配的档位，但不同视频的预算差别很大。80 KB 是本轮五档中唯一能在 18 条视频上全部用历史 H.264 点夹住的预算。按每个实际 rANS 文件的字节数，在相邻两个 H.264 实测点之间对数字节线性插值，未外推。后者是估算。","",
                  "|场景|数量|QP32 平均 KB|平均帧间变化|平均纹理梯度|时间相关|QP32 ΔY|QP32 ΔLPIPS|80 KB ΔY 估算|","|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name in NAMES:
        a=[c for c in clips if c["group"]==name]
        def avg(k):
            return mean(c[k] for c in a)
        lines.append(f"|{name}|{len(a)}|{avg('qp32_bytes')/1000:.1f}|{avg('frame_change'):.2f}|"
                     f"{avg('texture'):.2f}|{avg('latent_t'):.3f}|{avg('qp32_y'):+.2f}|{avg('qp32_lp'):+.5f}|{avg('fixed80_y'):+.2f}|")
    lines.extend(["","## 固定预算的历史插值对照","","|KB|覆盖|平均 ΔY|中位 ΔY|rANS 更高|","|---|---:|---:|---:|---:|"])
    for b in (35000,80000,150000,220000,270000):
        a=[r["delta_y"] for r in interpolated if r["budget"]==b]
        lines.append(f"|{b//1000}|{len(a)}/18|{mean(a):+.2f}|{median(a):+.2f}|{sum(v>0 for v in a)}|")
    lines.extend(["","## 特征与亮度画质差的排序相关性","",
                  "帧间变化为参考画面相邻帧亮度绝对差的平均，包含运动、光照和遮挡。纹理梯度为相邻像素水平和垂直亮度绝对差的平均。latent 相关性取相邻位置的皮尔逊相关。表内为 Spearman 排名相关，正值表示该特征越高，rANS 相对画质越好。每次去掉一组提示词重算，报告范围以观察极端场景的影响。","",
                  "|特征|QP32 实测|80 KB 插值|80 KB 去一组范围|","|---|---:|---:|---:|"])
    for key,title in FEATURES.items():
        cv=[rho([r for r in clips if r["group"]!=g],key,"fixed80_y") for g in NAMES]
        lines.append(f"|{title}|{rho(clips,key,'qp32_y'):+.3f}|{rho(clips,key,'fixed80_y'):+.3f}|{min(cv):+.3f} 至 {max(cv):+.3f}|")
    lines.extend(["","## QP32 全部逐视频结果","","|视频|场景|预算 B|ΔY（dB）|ΔLPIPS|80 KB ΔY 估算|","|---|---|---:|---:|---:|---:|"])
    for c in sorted(clips,key=lambda row:row["qp32_y"],reverse=True):
        lines.append(f"|{c['sample']}|{c['group']}|{c['qp32_bytes']}|{c['qp32_y']:+.2f}|{c['qp32_lp']:+.5f}|{c['fixed80_y']:+.2f}|")
    lines.extend(["","每组仅 1 至 4 条，视频共享提示词，相关性属于探索性结果。不同预算的覆盖样本不同，不能用跨行平均值判断精确切换点。"])
    (OUT/"REPORT_zh.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
