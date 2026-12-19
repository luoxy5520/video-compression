import csv
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent / "results"
rows = list(csv.DictReader((out/"metrics.csv").open()))
assert len(rows) == 198 and all(r["verified"] == "True" for r in rows)
sizes = {(r["label"],r["sample"],r["mode"]):int(r["bytes"]) for r in rows}
assert len(sizes) == len(rows)
samples = sorted({r["sample"] for r in rows})
labels = ["q4","same_q6_symbols","base_near"]
lines = [
    "# E2.9 新打包下的无损时间差分",
    "",
    "E0 在 16 条验证视频上对 4 bit 量化整数做时间差分并存为 int16，平均文件从 127,943.7 增至 165,854.9 字节。E1.1 和 E1.2 已测试通道敏感性和混合精度，E1.3 测得首对时间切片相关系数 0.792、后续 0.883。E2.3 在学习式 I3 符号上测得时序概率模型相对原模型节省 15.215%。本轮只研究直接量化的最终 latent，保留全部量化信息。",
    "",
    "取 E2.8 的六条开发视频，直接读取 6 bit 和细量化的原整数，另从同源浮点 latent 生成 4 bit 对照。所有方案共用 E29A 文件格式，写入形状、量化尺度、模式、通道标志和 Zstd 数据。198 份临时文件全部经独立进程解码，逐元素验证整数和重建 latent。指标为逐视频完整文件节省率的算术平均，正值代表节省。括号内为文件变小的视频数。",
    "",
    "|变化|4 bit|6 bit|E2.8 细量化|",
    "|---|---:|---:|---:|",
]
for title, ref, test in [
    ("Token 顺序内，紧凑位打包改为逐字节偏移整数","token_pack","token_offset"),
    ("逐字节偏移整数改为有符号整数，保持 Token 顺序","token_offset","token_i8"),
    ("int8 从 Token 顺序改为按通道连续","token_i8","channel_i8"),
    ("按通道连续，紧凑位打包改为 int8","channel_pack","channel_i8"),
    ("按通道紧凑位打包改为 int16 时间差分","channel_pack","delta16"),
    ("按通道紧凑位打包改为 int8 时间差分","channel_pack","delta_all"),
    ("按通道 int8 改为 int16 时间差分","channel_i8","delta16"),
    ("按通道 int8 改为 int8 时间差分","channel_i8","delta_all"),
    ("按通道 int8 改为从第三片开始差分","channel_i8","delta_late"),
    ("按通道 int8 改为逐通道选择差分","channel_i8","delta_selected"),
]:
    cells = []
    for label in labels:
        values = [100*(1-sizes[label,i,test]/sizes[label,i,ref]) for i in samples]
        cells.append(f"{mean(values):+.3f}%（{sum(v>0 for v in values)}/6）")
    lines.append("|"+title+"|"+"|".join(cells)+"|")
lines.extend(["","## 与实际 E2.8 文件直接比较","","|视频|6 bit 原文件 → 差分文件（字节）|细量化原文件 → 差分文件（字节）|","|---|---:|---:|"])
for sample in samples:
    pairs = [f"{r['original']} → {r['bytes']}" for lab in labels[1:] for r in rows
             if r["label"]==lab and r["mode"]=="delta_all" and r["sample"]==sample]
    lines.append("|"+sample+"|"+"|".join(pairs)+"|")
lines.extend(["","原 E2.8 与本轮文件头略有区别。4 bit 复测采用同一批六条开发样本和新容器，不能当作对 E0 原 16 条的逐文件复现。首片完整保存，后续每片相对前一片存有符号整数差。仅适用于差值在 int8 范围内的输入，本轮已逐项检查。逐通道策略根据单通道单独压缩长度决策，合并后统一压缩。"])
(out/"REPORT_zh.md").write_text("\n".join(lines)+"\n")
