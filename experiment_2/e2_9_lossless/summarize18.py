"""Pair development scenes, retaining only directly measured near-rate comparisons."""
import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"expanded"
items = json.loads((ROOT/"inputs.json").read_text())
rows = []
for item in items:
    scene = OUT/item["sample"]
    quality = json.loads((scene/"quality.json").read_text())
    records = json.loads((scene/"records.json").read_text())
    assert len(records)==15 and len(quality)==7
    extra = json.loads((scene/"horizontal_size.json").read_text())
    quality["horizontal_refined"] = json.loads((scene/"horizontal_quality.json").read_text())
    records.append(dict(label="horizontal_refined",mode="delta_x",encode_ms="",decode_ms="",mse="",**extra))
    for r in records:
        name = r["label"]
        target = item["targets"].get(name)
        values = quality[name.split("_delta_")[0]]
        r.update(sample=item["sample"], screen=bool(item["fine"]), **values)
        r["historical_y"] = target["psnr_y"] if target else ""
        if r["budget"] and "_delta_" not in name:
            assert r["bytes"] <= r["budget"]
        r["near"] = bool(r["budget"] and r["bytes"] >= .995*r["budget"])
        rows.append(r)
index = {(r["sample"],r["label"]):r for r in rows}
assert len(index)==288
with (OUT/"metrics.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

lines=["# E2.9 完整开发集验证", "",
       "18 条历史开发视频均来自 dataset_manifest，按原路径读取 final_latent.pt，统一由 Wan VAE 从全精度 latent 生成参考。原六条使用 E2.8 已选步长系数，其余十二条按原 6 bit 紧凑码流预算搜索细量化系数。历史文件与此前现场生成的 latent 来源不同。旧六条与新增十二条共享提示词，均为开发数据。", "",
       "## 固定量化整数的无损压缩", "",
       "同一文件格式、同一组量化整数，以逐通道 int8 加 Zstd 为对照。节省率为各视频完整文件节省比例的算术平均。时间差值按字节取模，解码按相反顺序累加，逐元素检验整数与重建 latent。空间差分作用于时间差分后的数据。", "",
       "|精度及方法|原六条|新增十二条|全部|文件变小|最差到最好|",
       "|---|---:|---:|---:|---:|---:|"]
for name in ("q6","fine"):
    for mode in ("all","x","y","xy"):
        selected=[r for r in rows if r["label"]==name+"_delta_"+mode]
        def saving(r):
            return 100*(1-r["bytes"]/r["budget"])
        a,b=([saving(r) for r in selected if r["screen"]==group] for group in (True,False))
        label={"all":"时间","x":"时间加水平","y":"时间加垂直","xy":"时间加双向空间"}[mode]
        lines.append(f"|{name} {label}|{mean(a):.2f}%|{mean(b):.2f}%|{mean(a+b):.2f}%|"
                     f"{sum(x>0 for x in a+b)}/18|{min(a+b):.2f}% 至 {max(a+b):.2f}%|")
lines.extend(["","## 原预算内提高精度","","horizontal 为观察开发集字节结果后补选的时间加水平差分，共用 fine 预算。以实际文件不超预算且最多小 0.5% 为近等码率条件。候选通过搜索量化步长确定，使用独立进程恢复的文件测量整段视频画质。LPIPS 下降表示感知误差减小。","","|预算|命中|平均节省|原 LPIPS|新 LPIPS|改善视频|平均 PSNR-Y 增量|","|---|---:|---:|---:|---:|---:|---:|"])
for name in ("q6","fine","horizontal"):
    selected=[r for r in rows if r["label"]==name+"_refined" and r["near"]]
    pairs=[(index[r["sample"],"fine" if name=="horizontal" else name],r) for r in selected]
    if pairs:
        lines.append(f"|{name}|{len(pairs)}/18|{mean(100*(1-y['bytes']/x['bytes']) for x,y in pairs):.3f}%|"
                     f"{mean(x['lpips'] for x,y in pairs):.6f}|{mean(y['lpips'] for x,y in pairs):.6f}|"
                     f"{sum(x['lpips']>y['lpips'] for x,y in pairs)}/{len(pairs)}|"
                     f"{mean(y['psnr_y']-x['psnr_y'] for x,y in pairs):+.3f} dB|")
lines.extend(["","## 与历史学习式模型对照","","每条视频以历史模型实测字节数为上限，重新编码直接时间差分文件。亮度 PSNR 差为本轮减去历史记录。只计近等码率覆盖样本，模型权重未计入码流。E2.3 选用开发集 F3 250 步点，不能代表整条模型曲线。","","|历史配置|覆盖|配对目标平均字节|本轮 PSNR-Y|历史 PSNR-Y|平均差|本轮更高|","|---|---:|---:|---:|---:|---:|---:|"])
for name in items[0]["targets"]:
    a=[r for r in rows if r["label"]==name and r["near"]]
    if a:
        delta=[r["psnr_y"]-r["historical_y"] for r in a]
        lines.append(f"|{name}|{len(a)}/18|{mean(r['budget'] for r in a):.0f}|{mean(r['psnr_y'] for r in a):.3f}|"
                     f"{mean(r['historical_y'] for r in a):.3f}|{mean(delta):+.3f} dB|{sum(d>0 for d in delta)}/{len(a)}|")
    else:
        lines.append(f"|{name}|0/18|—|—|—|—|—|")
lines.extend(["","## 单次 CPU 计时","","各视频一次最终编码的耗时中位数。编码含量化、转换和 Zstd，解码含本地读取与逆变换，均不含预算搜索、进程启动和 VAE。两组 CPU 任务并行，数字仅作开销参考。",""])
for label in ("fine","fine_delta_all","fine_refined"):
    a=[r for r in rows if r["label"]==label]
    lines.append(f"- {label} 编码 {median(r['encode_ms'] for r in a):.2f} ms，解码 {median(r['decode_ms'] for r in a):.2f} ms。")
(OUT/"REPORT_zh.md").write_text("\n".join(lines)+"\n")

outside = [r for r in rows if r["label"]=="horizontal_refined" and not r["near"]]
with (OUT/"REPORT_zh.md").open("a") as report:
    report.write("\n## 水平差分在精度上限处的六条视频\n\n")
    report.write("搜索步长系数下限为 0.245，接近有符号字节可容纳的最大量化范围。以下记录保留实际文件差，单独统计。\n\n")
    report.write("|样本|节省字节比例|原 LPIPS|新 LPIPS|\n|---|---:|---:|---:|\n")
    for r in outside:
        original = index[r["sample"],"fine"]
        report.write(f"|{r['sample']}|{100*(1-r['bytes']/r['budget']):.2f}%|{original['lpips']:.6f}|{r['lpips']:.6f}|\n")
    report.write("\n水平预测来自本批数据上的方向筛选。历史学习式对照使用时间差分，历史画质沿用既有记录，未重新训练。低预算 F3 对照仅检验直接时间差分，不能据此判断其他压缩模式的上限。\n")
