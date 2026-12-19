"""Aggregate strict under-budget matches and expose individual sample coverage."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"/"B2"


def main():
    with (ROOT/"development_roster.csv").open() as handle:
        samples = [r["sample"] for r in csv.DictReader(handle) if r["screen6"]=="1"]
    assert all((OUT/sample/"DONE.json").exists() for sample in samples)
    rows = []
    for sample in samples:
        directory = OUT/sample
        baseline = json.loads((directory/"uniform.json").read_text())
        for path in sorted(directory.glob("*.json")):
            if path.name in ("DONE.json","probe.json","search.json"):
                continue
            row = json.loads(path.read_text())
            assert row["bytes"] <= baseline["bytes"] == row["target_bytes"]
            row["delta_lpips"] = row["lpips"]-baseline["lpips"]
            rows.append(row)
    with (OUT/"metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# E2.7 近等码率复测", "",
             "各候选与同视频均匀 6 bit 比较。近等码率要求文件不超过基线且相差至多 0.5%。只报告真实文件，LPIPS 负差代表画质改善。离线分配使用 20 个已测区域，局部干预效果不构成全图最优上限。","",
             "|方案|命中|平均节省字节比例|平均 ΔLPIPS|LPIPS 改善视频|",
             "|---|---:|---:|---:|---:|"]
    for label in sorted({r["label"] for r in rows} - {"uniform"}):
        matched = [r for r in rows if r["label"] == label and r["near_match"]]
        if not matched:
            lines.append(f"|{label}|0/6|—|—|—|")
            continue
        hits = sum(r["delta_lpips"]<0 for r in matched)
        lines.append(f"|{label}|{len(matched)}/6|{mean(r['relative_gap'] for r in matched):.3%}|"
                     f"{mean(r['delta_lpips'] for r in matched):+.6f}|{hits}/{len(matched)}|")
    lines += ["","各行覆盖视频可能不同。直接比较两行时应检查双方都命中的视频。文件实际大小、画质和逐视频差值见 metrics.csv。"]
    (OUT/"REPORT_zh.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
