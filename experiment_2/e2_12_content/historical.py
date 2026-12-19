"""Cross-check content effects using the archived E1 and E2.11 measurements."""
from analysis import E2, OUT, NAMES, interpolate, rho, write
import csv
import json
from statistics import mean,median

OUT.mkdir(exist_ok=True)
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

channels=read(E2.parent/"experiment_1/results/E1_1/channel_statistics.csv")
roster=read(E2/"e2_7_compute_compression/development_roster.csv")
pool=json.loads((E2/"training_diagnosis/results/development_pool/rows.json").read_text())
metrics={(r["sample"],r["label"]):r for r in read(E2/"e2_11_rans/results/metrics.csv")}
items={r["sample"]:r for r in json.loads((E2/"e2_11_rans/inputs.json").read_text())}
features=["temporal_corr","horizontal_corr","vertical_corr","symbol_entropy"]
clips=[]
pairs=[]
fixed=[]
for entry in roster:
    s=entry["sample"]
    a=[r for r in channels if r["sample"]==s]
    assert len(a)==16
    group=NAMES[int(entry["prompt_cluster"])-1]
    clip=dict(sample=s,group=group,**{k:mean(float(r[k]) for r in a) for k in features})
    h=[r for r in pool if r["video"]==items[s]["path"] and r["method"].startswith("H264_medium")]
    assert len(h)==7
    points=sorted((r["actual_bytes"],r["psnr_y"]) for r in h)
    for qp in (22,28,32):
        key=f"H264_medium_QP{qp}"
        m=metrics[s,key]
        original=next(r for r in h if r["method"]==key)
        assert int(m["budget"])==original["actual_bytes"] and abs(float(m["historical_y"])-original["psnr_y"])<1e-6
        delta=float(m["psnr_y"])-original["psnr_y"]
        pairs.append(dict(sample=s,group=group,qp=qp,h_bytes=m["budget"],rans_bytes=m["bytes"],near=m["near"],delta_y=delta))
        if qp==32:
            clip.update(qp32_bytes=int(m["budget"]),qp32_y=delta)
    for b in (35000,80000,150000,220000,270000):
        m=metrics[s,str(b)]
        size=int(m["bytes"])
        if m["near"]!="True":
            continue
        estimate=interpolate(points,size)
        if estimate is None:
            continue
        delta=float(m["psnr_y"])-estimate
        fixed.append(dict(sample=s,group=group,budget=b,bytes=size,rans_y=m["psnr_y"],estimated_h_y=estimate,delta_y=delta))
        if b==80000:
            clip["fixed80_y"]=delta
    clips.append(clip)
assert len(pairs)==54 and all("fixed80_y" in c for c in clips)
write("archived_features.csv",clips)
write("archived_pairs.csv",pairs)
write("archived_fixed.csv",fixed)
lines=["# E2.12 历史数据交叉验证","","使用 E1 每通道统计的算术平均、E2.11 实测画质及历史 x264 medium 七个量化档位。全部 54 组预算和历史亮度 PSNR 已按源文件路径核对。场景按提示词简写。差值为 rANS 减 H.264 的亮度 PSNR，正值表示 rANS 更好。QP32 全部 18 条文件相差不超过 0.5%。固定预算列在同一条视频的相邻 H.264 实测点之间，按文件字节对数线性插值，未外推。","","|场景|样本|QP32 平均 KB|QP32 差 dB|80 KB 差 dB（估算）|时间相关|水平相关|","|---|---:|---:|---:|---:|---:|---:|"]
for g in NAMES:
    a=[c for c in clips if c["group"]==g]
    def avg(k):
        return mean(c[k] for c in a)
    lines.append(f"|{g}|{len(a)}|{avg('qp32_bytes')/1000:.1f}|{avg('qp32_y'):+.2f}|{avg('fixed80_y'):+.2f}|{avg('temporal_corr'):.3f}|{avg('horizontal_corr'):.3f}|")
lines+=["","|固定预算 KB|插值覆盖|平均差 dB|中位差 dB|rANS 更高|","|---|---:|---:|---:|---:|"]
for b in sorted(set(r["budget"] for r in fixed)):
    a=[r["delta_y"] for r in fixed if r["budget"]==b]
    lines.append(f"|{b//1000}|{len(a)}/18|{mean(a):+.2f}|{median(a):+.2f}|{sum(x>0 for x in a)}/{len(a)}|")
lines+=["","不同预算覆盖不同视频。以下为特征与画质差的 Spearman 排名相关。按提示词组依次剔除一组重算，检查单一场景对结果的影响。","","|特征|QP32 实测|80 KB 插值|80 KB 去一组范围|","|---|---:|---:|---:|"]
for key in features+["qp32_bytes"]:
    cv=[rho([c for c in clips if c["group"]!=g],key,"fixed80_y") for g in NAMES]
    lines.append(f"|{key}|{rho(clips,key,'qp32_y'):+.3f}|{rho(clips,key,'fixed80_y'):+.3f}|{min(cv):+.3f} 至 {max(cv):+.3f}|")
lines+=["","|视频|提示词场景|QP32 字节|QP32 差 dB|80 KB 差 dB（估算）|","|---|---|---:|---:|---:|"]
for c in sorted(clips,key=lambda c:c["qp32_y"],reverse=True):
    lines.append(f"|{c['sample']}|{c['group']}|{c['qp32_bytes']}|{c['qp32_y']:+.2f}|{c['fixed80_y']:+.2f}|")
lines+=["","六个提示词组各有 1 至 4 条，仅限开发集。E1 的逐通道统计与新测的全张量统计口径不同。本表只使用归档数据，未纳入服务器新测的 RGB 画质和内容特征。"]
(OUT/"ARCHIVE_zh.md").write_text("\n".join(lines)+"\n")
