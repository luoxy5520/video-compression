"""Combine six audited scenes and report actual coverage of the bitrate limit."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    scenes = sorted(RESULTS.glob("sample_*"))
    assert len(scenes) == 6, "Expected six completed scenes"
    metrics = []
    audit_stats = defaultdict(list)
    scene_rows = []
    for scene in scenes:
        audit = read_csv(scene / "byte_audit.csv")
        search = json.loads((scene / "search.json").read_text())
        quality = read_csv(scene / "quality.csv")
        assert len(audit) == 41
        assert {row["label"] for row in quality} == {"uniform", *search["chosen"]}
        assert all(int(row["bytes"]) <= search["budget"] for row in quality)
        assert all((search["budget"] - int(row["bytes"])) / search["budget"] <= .005 for row in quality)
        baseline = audit[0]
        for row in audit[1:]:
            for key in ("packed_bytes", "header", "scales", "allocation", "payload", "bytes",
                        "grouped_i8_zstd_payload", "token_order_i8_zstd_payload"):
                audit_stats[row["mode"], key].append(int(row[key]) - int(baseline[key]))
            audit_stats[row["mode"], "order_penalty"].append(
                int(row["grouped_i8_zstd_payload"]) - int(row["token_order_i8_zstd_payload"])
            )
        mask_count = []
        for count in (1, 2):
            selected = [row for row in search["rows"] if len(row["high"]) == count]
            tested = len(selected)
            feasible = sum(row["bytes"] <= search["budget"] for row in selected)
            near = sum(row["near"] for row in selected)
            mask_count.append(f"{tested}/{feasible}/{near}")
        candidates = [row for row in quality if row["label"] != "uniform"]
        best = min(candidates, key=lambda row: float(row["delta_lpips"]), default=None)
        scene_rows.append(f"|{scene.name}|{'|'.join(mask_count)}|"
                          + (f"{best['label']}|{int(best['budget'])-int(best['bytes'])}|"
                             f"{float(best['delta_lpips']):+.8f}|" if best else "—|—|—|"))
        metrics.extend(quality)
    with (RESULTS / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    lines = [
        "# E2.8 前两阶段实测",
        "",
        "复用 E2.7 的六条开发视频、最终 latent 和区域探针。每条视频以均匀 6 bit 的真实完整文件为预算。画质以全精度 latent 解码的视频为参考，LPIPS 越低越好。",
        "",
        "## Stage 1 码流开销",
        "",
        "每条视频对 20 个区域分别升到 7 bit 或降到 5 bit，共 240 次实际完整文件测量。下表为相对同视频均匀基线的字节变化。8 bit 符号项用于隔离同一序列化方式下排列顺序对 Zstd 的影响，只统计 Zstd 主载荷。",
        "",
        "|操作|分项|平均变化（字节）|中位数（字节）|增加次数|",
        "|---|---|---:|---:|---:|",
    ]
    labels = {"packed_bytes":"原始位打包", "header":"头部", "scales":"量化尺度",
              "allocation":"Zstd 后精度图", "payload":"现有码流 Zstd 主载荷", "bytes":"完整文件",
              "grouped_i8_zstd_payload":"8 bit 符号按位宽分组",
              "token_order_i8_zstd_payload":"8 bit 符号按 Token 顺序",
              "order_penalty":"同一组符号按位宽分组减去按 Token 顺序"}
    for (mode, key), values in audit_stats.items():
        lines.append(f"|{mode}|{labels[key]}|{mean(values):+.1f}|{median(values):+.1f}|"
                     f"{sum(value > 0 for value in values)}/{len(values)}|")
    lines.extend([
        "",
        "## Stage 2 固定升降数量的精度交换",
        "",
        "1 升 1 降穷举 20 个区域内的组合。2 升 2 降测量由局部 LPIPS 选出的候选和固定种子的随机候选。近等码率要求实际文件不大于基线且差距至多 0.5%。每个命中的组合规模分别评估按局部量化扰动排序的前 6 项、H2、随机及最接近预算的候选。逐视频最好值使用同一批视频挑选，只表示实测候选内的探索结果。",
        "",
        "|视频|1 升 1 降 测量/预算内/近等码率|2 升 2 降 测量/预算内/近等码率|最佳入围项|节省字节|ΔLPIPS|",
        "|---|---:|---:|---|---:|---:|",
        *scene_rows,
        "",
        "|规则|覆盖|平均 ΔLPIPS|改善视频|",
        "|---|---:|---:|---:|",
    ])
    for count in (1, 2):
        for rule in ("offline_1", "h2", "random", "closest"):
            selected = [float(row["delta_lpips"]) for row in metrics if row["label"] == f"{count}x{count}_{rule}"]
            if selected:
                lines.append(f"|{count}×{count} {rule}|{len(selected)}/6|{mean(selected):+.8f}|"
                             f"{sum(value < 0 for value in selected)}/{len(selected)}|")
    lines.extend(["", "指标取自独立进程解出的 latent。局部 LPIPS 只用于提名候选，不能相加推算整段视频质量。候选实际字节仍存在至多 0.5% 的差异。"])
    (RESULTS / "REPORT_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
