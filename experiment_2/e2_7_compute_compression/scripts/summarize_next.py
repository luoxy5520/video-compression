"""Summaries from completed output only, with paired local and real-rate checks."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]/"results"
phase = sys.argv[1]
out = root/phase
samples = sorted(p.parent for p in out.glob("*/DONE.json"))
assert len(samples)==6
pattern = "Q*_?.json" if phase=="B" else "[0-9]*.json"
rows = [json.loads(path.read_text()) for sample in samples for path in sorted(sample.glob(pattern))]
expected = (35 if all((p/"EXTENDED.json").exists() for p in samples) else 28) if phase=="B" else 150
assert len(rows)==len(samples)*expected
with (out/"metrics.csv").open("w") as f:
    writer=csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
rng=np.random.default_rng(27104)
lines=[f"# E2.7 {phase} 六场景结果",""]
if phase=="A2":
    lines.extend(["|视频|低 C 高 Q4 / 50|置换期望|置换 p（单侧）|其中 6 bit 改善的位置|两种代价低于或等于重复误差的位置 C/Q4|",
                 "|---|---:|---:|---:|---:|---:|"])
    for p in samples:
        by_operation = {op: sorted((r for r in rows if r["sample"]==p.name and r["operation"]==op),
                                   key=lambda r:r["token"]) for op in ("C","Q4","Q6")}
        assert [r["token"] for r in by_operation["C"]] == [r["token"] for r in by_operation["Q4"]]
        c,q = (np.array([r["local_lpips"] for r in by_operation[op]]) for op in ("C","Q4"))
        low, high = c <= np.quantile(c,.25), q >= np.quantile(q,.75)
        observed = np.sum(low & high)
        q6 = np.array([r["local_lpips"] for r in by_operation["Q6"]])
        recovered = np.sum(low & high & (q6 < q))
        slices=np.array([r["time_slice"] for r in by_operation["C"]])
        draws=np.zeros(10000)
        for sl in range(5):
            keep=slices==sl
            shuffled=high[keep][np.argsort(rng.random((10000,keep.sum())),axis=1)]
            draws += np.sum(low[keep] & shuffled,axis=1)
        noise=json.loads((p/"sampling.json").read_text())["reference_repeat_rmse"]
        unresolved=[sum(r["full_rgb_rmse"]<=noise for r in by_operation[op]) for op in ("C","Q4")]
        lines.append(f"|{p.name}|{observed}|{draws.mean():.2f}|{(1+(draws>=observed).sum())/10001:.4f}|{recovered}/{observed}|{unresolved[0]}/{unresolved[1]}|")
    lines += ["", "C 是单步复用误差，Q4 是 4 bit 量化误差。以局部 LPIPS 四分位数定义高低，置换保持视频和时间切片。单视频 p 值用于探索，采样位置相邻时可能相关。"]
else:
    lines += ["等码率锚点为逐视频均匀 6 bit 的实际文件长度。负值表示同等总字节数下的 LPIPS 较低。仅在实测码率区间插值。","",
              "|方法|覆盖视频|平均 ΔLPIPS|","|---|---:|---:|"]
    for label in ("Q1_27101","Q1_27102","Q1_27103","Q2","Q3","Q4","Q5"):
        deltas=[]
        for p in samples:
            sample=[r for r in rows if r["sample"]==p.name]
            baseline=next(r for r in sample if r["label"]=="Q0" and r["bits"]==6)
            points=sorted((r["bytes"],r["lpips"]) for r in sample if r["label"]==label)
            if points[0][0] <= baseline["bytes"] <= points[-1][0]:
                rate,quality=np.array(points).T
                value=np.interp(np.log(baseline["bytes"]),np.log(rate),quality)
                deltas.append(value-baseline["lpips"])
        delta=f"{np.mean(deltas):+.6f}" if deltas else "—"
        lines.append(f"|{label}|{len(deltas)}/6|{delta}|")
(out/"REPORT_zh.md").write_text("\n".join(lines)+"\n")
