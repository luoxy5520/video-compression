"""Aggregate 18-sample Step 1 Oracle Token-Skipping Probe results and generate summary tables & REPORT_zh.md."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_ci(values, n_boot=10000, seed=42):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, float(lo), float(hi)


def main():
    per_sample_dir = ROOT / "results/per_sample"
    rows = []
    for p in sorted(per_sample_dir.glob("*/*.json")):
        d = json.loads(p.read_text())
        rows.append(d)

    if not rows:
        raise RuntimeError(f"No result JSONs found under {per_sample_dir}")

    # Save flat CSV
    csv_fields = [
        "sample", "selector", "mode", "skip_ratio", "skip_start", "active_tokens",
        "psnr_y", "psnr_rgb", "ssim", "lpips", "dists", "latent_mse",
        "denoising_ms", "early_half_ms", "late_half_ms", "speedup_total", "speedup_late_half",
    ]
    with (ROOT / "results/all_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = dict(r)
            out.setdefault("speedup_total", 1.0)
            out.setdefault("speedup_late_half", 1.0)
            w.writerow(out)

    # Group by (skip_ratio, mode, selector)
    groups = defaultdict(list)
    by_sample_cfg = {}
    for r in rows:
        key = (r["skip_ratio"], r["mode"], r["selector"])
        groups[key].append(r)
        by_sample_cfg[(r["sample"], key)] = r

    order = [
        (0.0, "full", "full"),
        (0.30, "active_only", "oracle_l2"),
        (0.30, "active_only", "oracle_cos"),
        (0.30, "active_only", "random"),
        (0.30, "reuse_kv", "oracle_l2"),
        (0.30, "reuse_kv", "oracle_cos"),
        (0.30, "reuse_kv", "random"),
        (0.50, "active_only", "oracle_l2"),
        (0.50, "active_only", "oracle_cos"),
        (0.50, "active_only", "random"),
        (0.50, "reuse_kv", "oracle_l2"),
        (0.50, "reuse_kv", "oracle_cos"),
        (0.50, "reuse_kv", "random"),
    ]

    summary_rows = []
    for key in order:
        if key not in groups:
            continue
        items = groups[key]
        skip_ratio, mode, selector = key
        rec = dict(
            skip_ratio=skip_ratio,
            mode=mode,
            selector=selector,
            n_samples=len(items),
            active_tokens=items[0]["active_tokens"],
        )
        for metric in ("psnr_y", "ssim", "lpips", "dists", "latent_mse", "denoising_ms", "early_half_ms", "late_half_ms"):
            vals = [x[metric] for x in items]
            m, sd, lo, hi = bootstrap_ci(vals)
            rec[f"{metric}_mean"] = m
            rec[f"{metric}_std"] = sd
            rec[f"{metric}_ci95"] = [lo, hi]
        for metric in ("speedup_total", "speedup_late_half"):
            vals = [x.get(metric, 1.0) for x in items]
            m, sd, lo, hi = bootstrap_ci(vals)
            rec[f"{metric}_mean"] = m
            rec[f"{metric}_ci95"] = [lo, hi]
        summary_rows.append(rec)

    # Paired comparisons
    samples = sorted({r["sample"] for r in rows})
    paired = {}
    pairs = [
        ("oracle_l2_vs_random_ao_30", (0.30, "active_only", "oracle_l2"), (0.30, "active_only", "random")),
        ("oracle_l2_vs_random_kv_30", (0.30, "reuse_kv", "oracle_l2"), (0.30, "reuse_kv", "random")),
        ("oracle_cos_vs_random_kv_30", (0.30, "reuse_kv", "oracle_cos"), (0.30, "reuse_kv", "random")),
        ("reuse_kv_vs_ao_l2_30", (0.30, "reuse_kv", "oracle_l2"), (0.30, "active_only", "oracle_l2")),
        ("oracle_l2_vs_random_ao_50", (0.50, "active_only", "oracle_l2"), (0.50, "active_only", "random")),
        ("oracle_l2_vs_random_kv_50", (0.50, "reuse_kv", "oracle_l2"), (0.50, "reuse_kv", "random")),
        ("oracle_cos_vs_random_kv_50", (0.50, "reuse_kv", "oracle_cos"), (0.50, "reuse_kv", "random")),
        ("reuse_kv_vs_ao_l2_50", (0.50, "reuse_kv", "oracle_l2"), (0.50, "active_only", "oracle_l2")),
    ]
    for name, k_a, k_b in pairs:
        if all((s, k_a) in by_sample_cfg and (s, k_b) in by_sample_cfg for s in samples):
            paired[name] = {}
            for metric in ("psnr_y", "lpips", "dists", "denoising_ms", "late_half_ms"):
                diffs = [by_sample_cfg[(s, k_a)][metric] - by_sample_cfg[(s, k_b)][metric] for s in samples]
                m, sd, lo, hi = bootstrap_ci(diffs)
                paired[name][metric] = dict(mean=m, std=sd, ci95=[lo, hi])

    out_summary = dict(n_samples=len(samples), samples=samples, configs=summary_rows, paired=paired)
    (ROOT / "results/summary.json").write_text(json.dumps(out_summary, indent=2))

    # Print markdown table
    print("\n=== Step 1 Oracle Token-Skipping Probe Summary (18 dev samples, k=10..20) ===\n")
    hdr = "| Skip | Mode | Selector | N | PSNR-Y (dB) | SSIM | LPIPS (↓) | DISTS (↓) | Total ms | Total Speedup | Late k=10..20 ms | Late Speedup |"
    sep = "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(hdr)
    print(sep)
    for r in summary_rows:
        psnr_s = "∞ (ref)" if r["selector"] == "full" else f"{r['psnr_y_mean']:.2f}"
        print(
            f"| {int(r['skip_ratio']*100)}% | {r['mode']} | {r['selector']} | {r['n_samples']} | "
            f"{psnr_s} | {r['ssim_mean']:.4f} | {r['lpips_mean']:.4f} | {r['dists_mean']:.4f} | "
            f"{r['denoising_ms_mean']:.1f} | {r['speedup_total_mean']:.2f}x | "
            f"{r['late_half_ms_mean']:.1f} | {r['speedup_late_half_mean']:.2f}x |"
        )


if __name__ == "__main__":
    main()
