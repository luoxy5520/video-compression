"""Summarize the Stage 4 matches against the new uniform anchor."""
import csv
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "results" / "stage4"
METHODS = {"uniform": "新打包均匀量化", "h2": "H2",
           "reverse_h2": "反向 H2", "random": "固定种子随机", "latent_mse": "离线量化误差"}


def main():
    all_rows = []
    trials = []
    scenes = sorted(OUT.glob("sample_*"))
    assert len(scenes) == 6
    for scene in scenes:
        data = json.loads((scene / "search.json").read_text())
        trials.extend(data["trials"])
        with (scene / "quality.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert {row["method"] for row in rows} == {"uniform", *data["chosen"]}
        for row in rows:
            assert .995*int(row["budget"]) <= int(row["bytes"]) <= int(row["budget"])
            row["saving_bytes"] = int(row["budget"]) - int(row["bytes"])
        all_rows.extend(rows)
    with (OUT / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    lines = [
        "# E2.8 Stage 4 自适应分配与新均匀基线",
        "",
        f"六条开发视频共试编码 {len(trials)} 个配置。每条视频以 Stage 3 新打包的均匀细量化文件为预算，"
        "对照采用相同的 int8 符号顺序和 Zstd。自适应文件还包含区域精度图。"
        "每种方法都给 15% 的区域用更细的步长、15% 的区域用更粗的步长，搜索 5%、10% 和 20% 三种调整幅度。"
        "候选必须在基线的 99.5% 到 100% 实际字节范围内，再按 latent 均方误差选一个文件独立解码并测整段视频画质。",
        "",
        "H2 正向给去噪过程中变化较大的区域更细的精度，反向使用相反顺序。"
        "随机对照每条视频使用一个固定种子。离线方案根据各区域改变量化步长后的 latent 误差选区。",
        "",
        "|方法|覆盖|满足字节约束的候选|平均节省字节|平均 ΔLPIPS|LPIPS 改善|平均 ΔRGB PSNR|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, name in METHODS.items():
        selected = [r for r in all_rows if r["method"] == method]
        near = sum(r["method"] == method and r["near"] for r in trials)
        if not selected:
            lines.append(f"|{name}|0/6|{near}|—|—|—|—|")
            continue
        delta = [float(r["delta_lpips"]) for r in selected]
        psnr = [float(r["delta_psnr_rgb"]) for r in selected]
        lines.append(f"|{name}|{len(selected)}/6|{near if method != 'uniform' else '—'}|"
                     f"{mean(r['saving_bytes'] for r in selected):.1f}|{mean(delta):+.8f}|"
                     f"{sum(x<0 for x in delta)}/{len(delta)}|{mean(psnr):+.4f} dB|")
    indexed = {(r["sample"], r["method"]): r for r in all_rows}
    lines.extend(["", "|与固定种子随机分配配对比较|覆盖|平均 ΔLPIPS|LPIPS 改善|",
                  "|---|---:|---:|---:|"])
    for method in ("h2", "reverse_h2", "latent_mse"):
        pairs = [float(indexed[s.name, method]["lpips"])-float(indexed[s.name, "random"]["lpips"])
                 for s in scenes if (s.name, method) in indexed and (s.name, "random") in indexed]
        if pairs:
            lines.append(f"|{METHODS[method]}|{len(pairs)}|{mean(pairs):+.8f}|"
                         f"{sum(x<0 for x in pairs)}/{len(pairs)}|")
    lines.extend(["", "每个已测方案与同一条视频的均匀量化配对。ΔLPIPS 为负表示画面更接近全精度视频。"
                  "结果范围为一个码率锚点、固定区块大小、六条开发视频和自动画质指标。"])
    (OUT / "REPORT_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
