"""Summarize paired Stage 3 outcomes and actual byte budgets."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage3_extended"


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    scenes = sorted(OUT.glob("sample_*"))
    assert len(scenes) == 6
    originals = {row["sample"]: row for row in read(OUT.parent / "metrics.csv")
                 if row["label"] == "uniform"}
    all_rows = []
    searched = 0
    for scene in scenes:
        rows = read(scene / "quality.csv")
        search = json.loads((scene / "search.json").read_text())
        searched += len(search["trials"])
        labels = {row["label"]: row for row in rows}
        assert set(labels) == {"uniform", *search["selected"]}
        base = labels["uniform"]
        earlier = originals[scene.name]
        assert base["bytes"] == earlier["bytes"]
        assert abs(float(base["lpips"]) - float(earlier["lpips"])) < 1e-7
        assert float(labels["same_q6_symbols"]["delta_lpips"]) == 0
        for row in rows:
            size, budget = int(row["bytes"]), int(row["budget"])
            if row["label"] != "same_q6_symbols":
                assert size <= budget
            if row["label"].endswith("_near"):
                assert size >= .995*budget
            row["saving_pct"] = 100*(budget-size)/budget
            row["delta_psnr_rgb"] = float(row["psnr_rgb"]) - float(base["psnr_rgb"])
        all_rows.extend(rows)
    with (OUT / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    lines = [
        "# E2.8 Stage 3 分层残差与量化步长实测",
        "",
        f"复用六条开发视频的最终 latent 和 RGB 参考，共实际编码 {searched} 个配置。文件预算为原均匀 6 bit 码流的完整字节数，入选文件由独立进程解码。LPIPS 越低表示与全精度画面越接近，RGB PSNR 越高表示像素误差越小。",
        "",
        "基础层尝试较密的量化步长，并在同样的量化数值上选择更短的 Zstd 表示。增强层给部分数值补半个量化步长。码流包含补偿位置图、方向、基础层和头部。候选以 latent 的均方误差筛选，最终画质采用整段视频指标。近等码率要求文件不大于基线，且最多小 0.5%。",
        "",
        "|方案|覆盖视频|平均文件节省|平均 ΔLPIPS|LPIPS 改善视频|平均 ΔRGB PSNR|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {"same_q6_symbols":"原 6 bit 数值换封装", "base_only":"仅基础层",
             "base_near":"仅基础层（近等码率）", "residual":"基础层加残差",
             "residual_near":"基础层加残差（近等码率）"}
    for key, name in names.items():
        rows = [row for row in all_rows if row["label"] == key]
        if not rows:
            lines.append(f"|{name}|0/6|—|—|—|—|")
            continue
        delta = [float(row["delta_lpips"]) for row in rows]
        lines.append(f"|{name}|{len(rows)}/6|{mean(row['saving_pct'] for row in rows):+.3f}%|"
                     f"{mean(delta):+.8f}|{sum(x<0 for x in delta)}/{len(rows)}|"
                     f"{mean(row['delta_psnr_rgb'] for row in rows):+.4f} dB|")
    lines.extend(["", "## 每条视频的配对比较", "",
                  "|视频|仅基础层 ΔLPIPS|加残差 ΔLPIPS|残差方案节省|加残差比同一基础层多花字节|加残差相对同一基础层 ΔLPIPS|",
                  "|---|---:|---:|---:|---:|---:|"])
    for scene in scenes:
        rows = {row["label"]: row for row in all_rows if row["sample"] == scene.name}
        bare = rows.get("base_only")
        bare_cell = f"{float(bare['delta_lpips']):+.8f}" if bare else "—"
        if "residual" not in rows:
            lines.append(f"|{scene.name}|{bare_cell}|—|—|—|—|")
            continue
        enhanced, anchor = rows["residual"], rows["residual_base"]
        increment = int(enhanced["bytes"]) - int(anchor["bytes"])
        improvement = float(enhanced["lpips"]) - float(anchor["lpips"])
        lines.append(f"|{scene.name}|{bare_cell}|{float(enhanced['delta_lpips']):+.8f}|"
                     f"{enhanced['saving_pct']:+.3f}%|{increment}|{improvement:+.8f}|")
    indexed = {(row["sample"], row["label"]): row for row in all_rows}
    paired = []
    for scene in scenes:
        base = indexed.get((scene.name, "base_near"))
        enhanced = indexed.get((scene.name, "residual_near"))
        if base and enhanced:
            paired.append((float(enhanced["lpips"]) - float(base["lpips"]),
                           int(enhanced["bytes"]) - int(base["bytes"])))
    if paired:
        lines.extend(["", f"在两种方案都命中近等码率的 {len(paired)} 条视频上，"
                      f"加残差相对仅基础层的平均 LPIPS 差为 {mean(p[0] for p in paired):+.8f}，"
                      f"改善 {sum(p[0] < 0 for p in paired)}/{len(paired)} 条，"
                      f"平均实际文件差为 {mean(p[1] for p in paired):+.1f} 字节。"])
    lines.extend(["", "这六条是方法开发样本。搜索覆盖有限的量化步长和补偿比例，画质结果不能外推到其他码率或独立视频。"])
    (OUT / "REPORT_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
