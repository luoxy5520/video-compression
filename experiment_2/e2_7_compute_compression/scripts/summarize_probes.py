"""Summarize completed E2.7 smoke observations."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
output = root/"results"/"A1"
rows = []
for path in sorted(output.glob("*/DONE.json")):
    run = json.loads(path.read_text())["run"]
    for result in sorted(path.parent.glob("step*.json")):
        row = json.loads(result.read_text())
        if row["run"] == run:
            rows.append(row)
assert rows
with (output/"paired_probes.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
lines = ["# E2.7 五等分配对实测", "",
         "C 为第 19 步跳过指定位置造成的末端画质差异，Q 为降低最终 latent 精度造成的画质差异。三列分别为与全量未量化参考视频的 LPIPS。",
         "", "|视频|位置组|C|Q4|Q6|", "|---|---|---:|---:|---:|"]
for sample in sorted({r["sample"] for r in rows}):
    measures = {(r["group"],r["operation"]):r["lpips"]
                for r in rows if r["sample"] == sample and r["step"] == 19}
    for group in sorted({group for group, _ in measures}):
        c, q4, q6 = (measures[group, op] for op in ("C","Q4","Q6"))
        lines.append(f"|{sample}|{group}|{c:.6f}|{q4:.6f}|{q6:.6f}|")
    dc = measures["G1","C"] - measures["G5","C"]
    dq = measures["G1","Q4"] - measures["G5","Q4"]
    lines += [f"|{sample}|G1−G5|{dc:+.6f}|{dq:+.6f}|{measures['G1','Q6']-measures['G5','Q6']:+.6f}|"]
lines += ["", "五等分结果描述成组干预。判断同一 Token 是否同时适合少算和高精度保存，还需单位置配对干预。"]
(output/"REPORT_zh.md").write_text("\n".join(lines)+"\n")
