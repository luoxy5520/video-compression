"""B1 Statistical Summary, Pre-Registered Gate Evaluation, 5 Required Figures, and 4-Panel Case Videos.

Implements:
  - 10,000-iteration paired video-level bootstrap 95% CIs (seed=20261208) + 6-prompt-group cluster bootstrap
  - Matched-rate coverage & threshold sensitivity (0.01 / 0.02 / 0.03)
  - End-to-end latency breakdown (measured DiT/Codec/VAE + explicitly labeled estimated network transfer)
  - Five deliverable figure suites (300 DPI PNG + vector PDF)
  - Pre-registered 4-panel (V | V_a / U_c | U_ac) MP4 videos for best, median, worst, and tail failure cases
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b1 import (
    B1_ROOT,
    E2_6_ROOT,
    VIDEO_DURATION_S,
    load_dev_records,
    save_csv,
    save_json,
)

BOOTSTRAP_ITERS = 10000
BOOTSTRAP_SEED = 20261208

PROMPT_GROUP_ORDER = [
    "static_teacup",
    "periodic_metronome",
    "linear_toy_car",
    "pan_market_stalls",
    "occlusion_cyclist",
    "occlusion_skater",
]

PROMPT_GROUP_LABELS = {
    "static_teacup": "Static Teacup (n=1)",
    "periodic_metronome": "Metronome (n=4)",
    "linear_toy_car": "Linear Toy Car (n=1)",
    "pan_market_stalls": "Camera Pan Market (n=4)",
    "occlusion_cyclist": "Occlusion Cyclist (n=4)",
    "occlusion_skater": "Occlusion Skater (n=4)",
}


def bootstrap_mean_ci(vals: Sequence[float], n_boot: int = BOOTSTRAP_ITERS, seed: int = BOOTSTRAP_SEED) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean_v = float(np.mean(arr))
    if arr.size == 1:
        return (mean_v, mean_v, mean_v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (mean_v, float(lo), float(hi))


def bootstrap_ratio_of_sums_ci(
    num_vals: Sequence[float],
    den_vals: Sequence[float],
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float, float]:
    num = np.asarray(num_vals, dtype=np.float64)
    den = np.asarray(den_vals, dtype=np.float64)
    pt = float(np.sum(num) / max(float(np.sum(den)), 1e-12))
    if num.size <= 1:
        return (pt, pt, pt)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_boot, num.size))
    ratios = np.sum(num[idx], axis=1) / np.maximum(np.sum(den[idx], axis=1), 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return (pt, float(lo), float(hi))


def cluster_bootstrap_mean_ci(
    vals: Sequence[float],
    groups: Sequence[str],
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float, float, float]:
    """Cluster bootstrap resampling over prompt_group clusters + equal-weighted group mean."""
    by_g: Dict[str, List[float]] = {}
    for v, g in zip(vals, groups):
        by_g.setdefault(g, []).append(float(v))
    g_names = sorted(by_g.keys())
    g_means = np.array([np.mean(by_g[g]) for g in g_names], dtype=np.float64)
    eq_group_mean = float(np.mean(g_means))
    if len(g_names) <= 1:
        return (eq_group_mean, float(np.mean(vals)), float(np.mean(vals)), float(np.mean(vals)))

    g_arrays = [np.asarray(by_g[g], dtype=np.float64) for g in g_names]
    rng = np.random.default_rng(seed + 17)
    choices = rng.integers(0, len(g_names), size=(n_boot, len(g_names)))
    boot_means = np.empty(n_boot, dtype=np.float64)
    # Vectorized via group sums and group sizes!
    g_sums = np.array([np.sum(a) for a in g_arrays], dtype=np.float64)
    g_cnts = np.array([a.size for a in g_arrays], dtype=np.float64)
    boot_means = np.sum(g_sums[choices], axis=1) / np.sum(g_cnts[choices], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (eq_group_mean, float(np.mean(vals)), float(lo), float(hi))


def load_all_pair_dicts() -> List[Dict[str, Any]]:
    files = sorted((B1_ROOT / "results/pair_cache").glob("*/PAIR__*.json"))
    # Re-read from aggregated CSV or pair_cache? Let's load aggregated CSVs via evaluate_codec_pairs logic
    # Better: read b1_all_rows_combined.csv with typed conversion so matched_rate_delta is already populated!
    csv_path = B1_ROOT / "results/b1_all_rows_combined.csv"
    rows = []
    float_cols = {
        "skip_ratio", "A", "C", "M", "T", "rho", "Delta",
        "bpp_full", "bpp_accel", "kbps_full", "kbps_accel", "byte_ratio_accel_over_full",
        "matched_rate_delta", "matched_rate_C", "matched_rate_delta_dists", "matched_rate_delta_temporal",
        "temporal_error", "temporal_error_A", "temporal_error_C", "temporal_error_M", "temporal_delta",
        "A_dists", "C_dists", "M_dists", "T_dists", "rho_dists", "Delta_dists",
        "A_psnr_y", "C_psnr_y", "M_psnr_y", "T_psnr_y", "Delta_psnr_y",
        "A_ssim", "C_ssim", "M_ssim", "T_ssim", "Delta_ssim",
        "latent_mse_A", "latent_mse_C", "latent_mse_M", "latent_mse_T", "latent_mse_accel_self",
        "encode_ms_accel", "decode_ms_accel", "vae_ms_accel",
    }
    int_cols = {
        "seed", "skip_start", "bytes_full", "bytes_accel",
        "main_bytes_full", "hyper_bytes_full", "metadata_bytes_full",
        "main_bytes_accel", "hyper_bytes_accel", "metadata_bytes_accel",
    }
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            d: Dict[str, Any] = {}
            for k, v in r.items():
                if v == "NA" or v == "":
                    d[k] = None
                elif k in float_cols:
                    d[k] = float(v)
                elif k in int_cols:
                    d[k] = int(round(float(v)))
                elif k == "matched_rate_valid":
                    d[k] = (v.lower() == "true")
                else:
                    d[k] = v
            rows.append(d)
    return rows


def load_baselines_csv() -> List[Dict[str, Any]]:
    csv_path = B1_ROOT / "results/b1_codec_only_baselines.csv"
    rows = []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                dict(
                    sample=r["sample"],
                    prompt_group=r["prompt_group"],
                    seed=int(r["seed"]),
                    full_tag=r["full_tag"],
                    codec_family=r["codec_family"],
                    codec_config=r["codec_config"],
                    bytes_full=int(r["bytes_full"]),
                    bpp_full=float(r["bpp_full"]),
                    kbps_full=float(r["kbps_full"]),
                    C=float(r["C"]),
                    C_dists=float(r["C_dists"]),
                    C_psnr_y=float(r["C_psnr_y"]),
                    C_ssim=float(r["C_ssim"]),
                    temporal_error_C=float(r["temporal_error_C"]),
                    encode_ms_full=float(r["encode_ms_full"]),
                    decode_ms_full=float(r["decode_ms_full"]),
                    vae_ms_full=float(r["vae_ms_full"]),
                    dominated_lpips=(r["dominated_lpips"].lower() == "true"),
                    dominated_dists=(r["dominated_dists"].lower() == "true"),
                )
            )
    return rows


def compute_group_summaries_and_tests(rows: List[Dict[str, Any]], baselines: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[Tuple[str, str, str, str, str, float], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (r["codec_family"], r["codec_config"], r["stage"], r["selector"], r["mode"], round(r["skip_ratio"], 2))
        groups.setdefault(key, []).append(r)

    group_rows: List[Dict[str, Any]] = []
    for key, sub in sorted(groups.items()):
        cfam, cname, stage, sel, mode, sr = key
        sub.sort(key=lambda x: x["sample"])
        n = len(sub)
        pgs = [x["prompt_group"] for x in sub]

        a_vals = [x["A"] for x in sub]
        c_vals = [x["C"] for x in sub]
        m_vals = [x["M"] for x in sub]
        t_vals = [x["T"] for x in sub]
        d_vals = [x["Delta"] for x in sub]
        valid_rho_sub = [x for x in sub if x["rho"] is not None]
        rho_vals = [x["rho"] for x in valid_rho_sub]
        rho_pgs = [x["prompt_group"] for x in valid_rho_sub]

        a_mean, a_lo, a_hi = bootstrap_mean_ci(a_vals)
        c_mean, c_lo, c_hi = bootstrap_mean_ci(c_vals)
        m_mean, m_lo, m_hi = bootstrap_mean_ci(m_vals)
        t_mean, t_lo, t_hi = bootstrap_mean_ci(t_vals)
        d_mean, d_lo, d_hi = bootstrap_mean_ci(d_vals)
        rho_mean, rho_lo, rho_hi = bootstrap_mean_ci(rho_vals)
        eq_g_rho, _, cl_rho_lo, cl_rho_hi = cluster_bootstrap_mean_ci(rho_vals, rho_pgs)
        sum_ratio, sum_lo, sum_hi = bootstrap_ratio_of_sums_ci(m_vals, a_vals)

        mr_sub = [x for x in sub if x["matched_rate_valid"] and x["matched_rate_delta"] is not None]
        mr_vals = [x["matched_rate_delta"] for x in mr_sub]
        if len(mr_vals) >= 2:
            mr_mean, mr_lo, mr_hi = bootstrap_mean_ci(mr_vals)
            mr_worst = float(np.max(mr_vals))
            mr_worst_sample = max(mr_sub, key=lambda x: x["matched_rate_delta"])["sample"]
        elif len(mr_vals) == 1:
            mr_mean = mr_lo = mr_hi = mr_worst = float(mr_vals[0])
            mr_worst_sample = mr_sub[0]["sample"]
        else:
            mr_mean = mr_lo = mr_hi = mr_worst = None
            mr_worst_sample = None

        worst_delta_item = max(sub, key=lambda x: x["Delta"])
        worst_t_item = max(sub, key=lambda x: x["T"])

        rho_dists_vals = [x["rho_dists"] for x in sub if x["rho_dists"] is not None]
        rho_dists_mean, _, _ = bootstrap_mean_ci(rho_dists_vals)

        group_rows.append(
            dict(
                codec_family=cfam,
                codec_config=cname,
                stage=stage,
                selector=sel,
                mode=mode,
                skip_ratio=sr,
                n=n,
                small_A_na_count=n - len(valid_rho_sub),
                bytes_full_mean=float(np.mean([x["bytes_full"] for x in sub])),
                bytes_accel_mean=float(np.mean([x["bytes_accel"] for x in sub])),
                kbps_full_mean=float(np.mean([x["kbps_full"] for x in sub])),
                kbps_accel_mean=float(np.mean([x["kbps_accel"] for x in sub])),
                byte_ratio_mean=float(np.mean([x["byte_ratio_accel_over_full"] for x in sub])),
                A_mean=a_mean,
                C_mean=c_mean,
                M_mean=m_mean,
                T_mean=t_mean,
                rho_mean=rho_mean,
                rho_ci_low=rho_lo,
                rho_ci_high=rho_hi,
                rho_median=float(np.median(rho_vals)) if rho_vals else None,
                rho_iqr=float(np.percentile(rho_vals, 75) - np.percentile(rho_vals, 25)) if rho_vals else None,
                rho_min=float(np.min(rho_vals)) if rho_vals else None,
                rho_max=float(np.max(rho_vals)) if rho_vals else None,
                rho_equal_group_mean=eq_g_rho,
                rho_cluster_ci_low=cl_rho_lo,
                rho_cluster_ci_high=cl_rho_hi,
                sum_M_over_sum_A=sum_ratio,
                sum_ratio_ci_low=sum_lo,
                sum_ratio_ci_high=sum_hi,
                Delta_mean=d_mean,
                Delta_ci_low=d_lo,
                Delta_ci_high=d_hi,
                Delta_median=float(np.median(d_vals)),
                Delta_max=float(worst_delta_item["Delta"]),
                Delta_worst_sample=worst_delta_item["sample"],
                T_worst_sample=worst_t_item["sample"],
                T_max=float(worst_t_item["T"]),
                matched_rate_valid_n=len(mr_sub),
                matched_rate_coverage=f"{len(mr_sub)}/{n}",
                matched_rate_delta_mean=mr_mean,
                matched_rate_ci_low=mr_lo,
                matched_rate_ci_high=mr_hi,
                matched_rate_worst=mr_worst,
                matched_rate_worst_sample=mr_worst_sample,
                pass_attenuation_ci_lt_1=bool(rho_hi < 1.0),
                strong_attenuation_le_0p5=bool(rho_mean <= 0.5),
                pass_mr_thresh_0p01=bool(len(mr_sub) >= 15 and mr_hi is not None and mr_hi <= 0.01 and mr_worst <= 0.05),
                pass_mr_thresh_0p02=bool(len(mr_sub) >= 15 and mr_hi is not None and mr_hi <= 0.02 and mr_worst <= 0.05),
                pass_mr_thresh_0p03=bool(len(mr_sub) >= 15 and mr_hi is not None and mr_hi <= 0.03 and mr_worst <= 0.05),
                rho_dists_mean=rho_dists_mean,
                Delta_dists_mean=float(np.mean([x["Delta_dists"] for x in sub])),
                C_psnr_y_mean=float(np.mean([x["C_psnr_y"] for x in sub])),
                T_psnr_y_mean=float(np.mean([x["T_psnr_y"] for x in sub])),
                Delta_psnr_y_mean=float(np.mean([x["Delta_psnr_y"] for x in sub])),
                temporal_delta_mean=float(np.mean([x["temporal_delta"] for x in sub])),
            )
        )

    save_csv(B1_ROOT / "results/b1_group_summary.csv", group_rows)

    # Paired statistical tests across bitrates, selectors, modes, and step-skip
    by_tuple: Dict[Tuple[str, str, str, float, str], Dict[str, Any]] = {}
    for r in rows:
        by_tuple[(r["sample"], r["selector"], r["mode"], round(r["skip_ratio"], 2), r["codec_config"])] = r

    paired_tests: List[Dict[str, Any]] = []
    all_samples = sorted({r["sample"] for r in rows})

    def add_paired_diff(test_name: str, notes: str, pairs: List[Tuple[str, float, float]]) -> None:
        if not pairs:
            return
        diffs = [a - b for _, a, b in pairs]
        mean_d, lo_d, hi_d = bootstrap_mean_ci(diffs)
        paired_tests.append(
            dict(
                test_name=test_name,
                n=len(pairs),
                mean_diff=mean_d,
                ci_low=lo_d,
                ci_high=hi_d,
                median_diff=float(np.median(diffs)),
                min_diff=float(np.min(diffs)),
                max_diff=float(np.max(diffs)),
                ci_excludes_zero=bool(hi_d < 0.0 or lo_d > 0.0),
                ci_upper_lt_zero=bool(hi_d < 0.0),
                notes=notes,
            )
        )

    # 1. Rate-dependence tests: rho(low_rate) - rho(high_rate)
    rate_pairs_to_check = [
        ("E2_I3", "I3_lambda16", "I3_lambda1024", "Confounded by short-run I3 non-monotonic PSNR/LPIPS"),
        ("E2_I3", "I3_lambda16", "I3_lambda128", "E2 low vs mid lambda checkpoint"),
        ("LVC1", "LVC1_INT3_none", "LVC1_INT6_none", "Monotonic LVC1 mechanism control (INT3 vs INT6)"),
        ("LVC1", "LVC1_INT4_none", "LVC1_INT6_none", "Monotonic LVC1 mechanism control (INT4 vs INT6)"),
    ]
    for cfam, c_low, c_high, note in rate_pairs_to_check:
        for sel, mode, sr in [("oracle_l2", "reuse_kv", 0.30), ("oracle_l2", "reuse_kv", 0.50)]:
            pts_rho = []
            pts_delta = []
            for s in all_samples:
                k_lo = (s, sel, mode, sr, c_low)
                k_hi = (s, sel, mode, sr, c_high)
                if k_lo in by_tuple and k_hi in by_tuple:
                    r_lo, r_hi = by_tuple[k_lo], by_tuple[k_hi]
                    if r_lo["rho"] is not None and r_hi["rho"] is not None:
                        pts_rho.append((s, r_lo["rho"], r_hi["rho"]))
                    pts_delta.append((s, r_lo["Delta"], r_hi["Delta"]))
            add_paired_diff(
                f"rho_diff__{c_low}_minus_{c_high}__{sel}_{mode}_skip{int(sr*100)}",
                note,
                pts_rho,
            )
            add_paired_diff(
                f"Delta_diff__{c_low}_minus_{c_high}__{sel}_{mode}_skip{int(sr*100)}",
                note,
                pts_delta,
            )

    # 2. Selector retention tests: Random - Oracle-L2 (reuse_kv) on A, M, T
    all_codecs = sorted({r["codec_config"] for r in rows})
    for cname in all_codecs:
        for sr in (0.30, 0.50):
            pts_m, pts_t, pts_a = [], [], []
            for s in all_samples:
                ko = (s, "oracle_l2", "reuse_kv", sr, cname)
                kr = (s, "random", "reuse_kv", sr, cname)
                if ko in by_tuple and kr in by_tuple:
                    pts_a.append((s, by_tuple[kr]["A"], by_tuple[ko]["A"]))
                    pts_m.append((s, by_tuple[kr]["M"], by_tuple[ko]["M"]))
                    pts_t.append((s, by_tuple[kr]["T"], by_tuple[ko]["T"]))
            add_paired_diff(f"selector_T_Random_minus_OracleL2__skip{int(sr*100)}__{cname}", "Positive = Oracle-L2 still better after Codec", pts_t)
            add_paired_diff(f"selector_M_Random_minus_OracleL2__skip{int(sr*100)}__{cname}", "Difference relative to U_c", pts_m)

        # 3. Context mechanism: active_only - reuse_kv (Oracle-L2, 30%)
        pts_ao_t, pts_ao_m = [], []
        for s in all_samples:
            kkv = (s, "oracle_l2", "reuse_kv", 0.30, cname)
            kao = (s, "oracle_l2", "active_only", 0.30, cname)
            if kkv in by_tuple and kao in by_tuple:
                pts_ao_t.append((s, by_tuple[kao]["T"], by_tuple[kkv]["T"]))
                pts_ao_m.append((s, by_tuple[kao]["M"], by_tuple[kkv]["M"]))
        add_paired_diff(f"context_T_active_only_minus_reuse_kv__skip30__{cname}", "Positive = active_only still worse after Codec", pts_ao_t)

        # 4. B1-C Token skip (30% reuse_kv) vs E2.5 P3 S_delta (14 steps, 30% step skip)
        pts_b1c_rho, pts_b1c_t = [], []
        for s in all_samples:
            ktok = (s, "oracle_l2", "reuse_kv", 0.30, cname)
            kstp = (s, "S_delta", "step_skip", 0.30, cname)
            if ktok in by_tuple and kstp in by_tuple:
                if by_tuple[ktok]["rho"] is not None and by_tuple[kstp]["rho"] is not None:
                    pts_b1c_rho.append((s, by_tuple[ktok]["rho"], by_tuple[kstp]["rho"]))
                pts_b1c_t.append((s, by_tuple[ktok]["T"], by_tuple[kstp]["T"]))
        add_paired_diff(f"b1c_T_TokenSkip30_minus_Sdelta14__{cname}", "Negative = Token skip has lower total distortion T than S_delta 14-step", pts_b1c_t)
        add_paired_diff(f"b1c_rho_TokenSkip30_minus_Sdelta14__{cname}", "Negative = Token skip attenuates more strongly than S_delta 14-step", pts_b1c_rho)

    # 5. Spatial frequency HF vs LF attenuation & Motion vs BG ROI tests from diagnostic CSVs
    freq_csv = B1_ROOT / "results/diag_frequency.csv"
    if freq_csv.exists():
        f_rows = list(csv.DictReader(freq_csv.open()))
        for cname in all_codecs:
            sub_f = [
                x for x in f_rows
                if x["codec_config"] == cname and x["selector"] == "oracle_l2" and x["mode"] == "reuse_kv" and abs(float(x["skip_ratio"]) - 0.30) < 1e-3
            ]
            pts_hf_lf = [(x["sample"], float(x["atten_hf125_ratio"]), float(x["atten_lf125_ratio"])) for x in sub_f]
            add_paired_diff(
                f"freq_atten_HF125_minus_LF125__oracle_l2_reuse_kv_skip30__{cname}",
                "Negative = High spatial frequency residual attenuates MORE than low frequency",
                pts_hf_lf,
            )

    roi_csv = B1_ROOT / "results/diag_roi.csv"
    if roi_csv.exists():
        r_rows = list(csv.DictReader(roi_csv.open()))
        for cname in all_codecs:
            sub_r = [
                x for x in r_rows
                if x["codec_config"] == cname and x["selector"] == "oracle_l2" and x["mode"] == "reuse_kv" and abs(float(x["skip_ratio"]) - 0.30) < 1e-3
                and x["rho_motion_crop"] != "NA" and x["rho_bg_crop"] != "NA"
            ]
            pts_roi_delta = [(x["sample"], float(x["Delta_motion_crop"]), float(x["Delta_bg_crop"])) for x in sub_r]
            add_paired_diff(
                f"roi_Delta_MotionCrop_minus_BgCrop__oracle_l2_reuse_kv_skip30__{cname}",
                "Positive = Motion/subject ROI suffers larger extra perceptual loss Delta than background",
                pts_roi_delta,
            )

    save_csv(B1_ROOT / "results/b1_paired_tests.csv", paired_tests)
    return dict(group_rows=group_rows, paired_tests=paired_tests)


def build_latency_chain_table(rows: List[Dict[str, Any]], baselines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build Section 6 end-to-end latency table: T_DiT + T_route + T_encode + 8*Bytes/BW(est) + T_decode + T_VAE."""
    # Load Step 1 historical DiT timings (18-sample mean & median)
    step1_csv = E2_6_ROOT / "results/all_rows.csv"
    dit_times: Dict[Tuple[str, str, int], List[float]] = {}
    with step1_csv.open("r", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["selector"], r["mode"], int(round(float(r["skip_ratio"]) * 100)))
            dit_times.setdefault(key, []).append(float(r["denoising_ms"]))

    full_dit_ms = float(np.mean(dit_times[("full", "full", 0)]))
    latency_rows: List[Dict[str, Any]] = []

    # Full baselines
    by_base_codec: Dict[str, List[Dict[str, Any]]] = {}
    for b in baselines:
        if b["full_tag"] == "step1_full":
            by_base_codec.setdefault(b["codec_config"], []).append(b)

    for cname, bsub in sorted(by_base_codec.items()):
        cfam = bsub[0]["codec_family"]
        b_mean = float(np.mean([x["bytes_full"] for x in bsub]))
        enc_ms = float(np.mean([x["encode_ms_full"] for x in bsub]))
        dec_ms = float(np.mean([x["decode_ms_full"] for x in bsub]))
        vae_ms = float(np.mean([x["vae_ms_full"] for x in bsub]))
        c_mean = float(np.mean([x["C"] for x in bsub]))
        net_2m = 8.0 * b_mean / 2e6 * 1000.0
        net_5m = 8.0 * b_mean / 5e6 * 1000.0
        net_20m = 8.0 * b_mean / 20e6 * 1000.0
        compute_ms = full_dit_ms + enc_ms + dec_ms + vae_ms
        latency_rows.append(
            dict(
                codec_family=cfam,
                codec_config=cname,
                config_label="full_0pct",
                selector="full",
                mode="full",
                skip_ratio=0.0,
                T_DiT_measured_ms=full_dit_ms,
                T_route_ideal_zero_ms=0.0,
                T_route_oracle_offline_ms=0.0,
                T_encode_measured_ms=enc_ms,
                T_decode_measured_ms=dec_ms,
                T_VAE_measured_ms=vae_ms,
                mean_bytes=b_mean,
                T_net_est_2Mbps_ms=net_2m,
                T_net_est_5Mbps_ms=net_5m,
                T_net_est_20Mbps_ms=net_20m,
                total_compute_only_ideal_ms=compute_ms,
                total_chain_est_2Mbps_ideal_ms=compute_ms + net_2m,
                total_chain_est_5Mbps_ideal_ms=compute_ms + net_5m,
                total_chain_est_20Mbps_ideal_ms=compute_ms + net_20m,
                speedup_chain_5Mbps_ideal=1.0,
                T_lpips_mean=c_mean,
                Delta_lpips_mean=0.0,
                note="Measured DiT+Encode+Decode+VAE; network term explicitly ESTIMATED from mean Bytes.",
            )
        )

    base_5m_lookup = {
        r["codec_config"]: r["total_chain_est_5Mbps_ideal_ms"]
        for r in latency_rows
    }

    # Accelerated Step 1 configs
    by_acc_codec: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = {}
    for r in rows:
        if r["stage"] in ("B1-A", "B1-B"):
            key = (r["codec_config"], r["selector"], r["mode"], int(round(r["skip_ratio"] * 100)))
            by_acc_codec.setdefault(key, []).append(r)

    for (cname, sel, mode, pct), asub in sorted(by_acc_codec.items()):
        if (sel, mode, pct) not in dit_times:
            continue
        cfam = asub[0]["codec_family"]
        dit_ms = float(np.mean(dit_times[(sel, mode, pct)]))
        b_mean = float(np.mean([x["bytes_accel"] for x in asub]))
        enc_ms = float(np.mean([x["encode_ms_accel"] for x in asub]))
        dec_ms = float(np.mean([x["decode_ms_accel"] for x in asub]))
        vae_ms = float(np.mean([x["vae_ms_accel"] for x in asub]))
        t_mean = float(np.mean([x["T"] for x in asub]))
        d_mean = float(np.mean([x["Delta"] for x in asub]))

        net_2m = 8.0 * b_mean / 2e6 * 1000.0
        net_5m = 8.0 * b_mean / 5e6 * 1000.0
        net_20m = 8.0 * b_mean / 20e6 * 1000.0
        oracle_route_ms = full_dit_ms if sel.startswith("oracle") else 0.0
        compute_ideal = dit_ms + enc_ms + dec_ms + vae_ms
        chain_5m = compute_ideal + net_5m
        base_5m = base_5m_lookup.get(cname, chain_5m)

        latency_rows.append(
            dict(
                codec_family=cfam,
                codec_config=cname,
                config_label=f"{sel}_{mode}_{pct}pct",
                selector=sel,
                mode=mode,
                skip_ratio=pct / 100.0,
                T_DiT_measured_ms=dit_ms,
                T_route_ideal_zero_ms=0.0,
                T_route_oracle_offline_ms=oracle_route_ms,
                T_encode_measured_ms=enc_ms,
                T_decode_measured_ms=dec_ms,
                T_VAE_measured_ms=vae_ms,
                mean_bytes=b_mean,
                T_net_est_2Mbps_ms=net_2m,
                T_net_est_5Mbps_ms=net_5m,
                T_net_est_20Mbps_ms=net_20m,
                total_compute_only_ideal_ms=compute_ideal,
                total_chain_est_2Mbps_ideal_ms=compute_ideal + net_2m,
                total_chain_est_5Mbps_ideal_ms=chain_5m,
                total_chain_est_20Mbps_ideal_ms=compute_ideal + net_20m,
                speedup_chain_5Mbps_ideal=float(base_5m / chain_5m),
                T_lpips_mean=t_mean,
                Delta_lpips_mean=d_mean,
                note=(
                    "Oracle offline pre-run excluded from ideal upper-bound column and listed in T_route_oracle_offline_ms; "
                    "network term ESTIMATED."
                ),
            )
        )

    save_csv(B1_ROOT / "results/b1_latency_chain.csv", latency_rows)
    return latency_rows


def plot_all_figures(
    rows: List[Dict[str, Any]],
    baselines: List[Dict[str, Any]],
    group_rows: List[Dict[str, Any]],
    latency_rows: List[Dict[str, Any]],
) -> None:
    fig_dir = B1_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    samples_18 = [r["sample"] for r in load_dev_records()]

    # --- FIGURE 1: Per-Sample Real Bytes vs LPIPS RD Curves (3x6 grid across all 18 samples) ---
    fig, axes = plt.subplots(3, 6, figsize=(18, 9.5), sharex=True, sharey=True)
    for idx, sid in enumerate(samples_18):
        ax = axes[idx // 6, idx % 6]
        pg = next((b["prompt_group"] for b in baselines if b["sample"] == sid), "")

        for cfam, color_base, ls_base, lbl_prefix in [
            ("E2_I3", "#d95f02", "-", "E2 I3"),
            ("LVC1", "#1b9e77", "--", "LVC1 Ctrl"),
        ]:
            b_sub = sorted(
                [b for b in baselines if b["sample"] == sid and b["full_tag"] == "step1_full" and b["codec_family"] == cfam],
                key=lambda x: x["bytes_full"],
            )
            if b_sub:
                xs = [b["bytes_full"] / 1024.0 for b in b_sub]
                ys = [b["C"] for b in b_sub]
                ax.plot(xs, ys, ls=ls_base, marker="o", ms=4.5, lw=1.4, color=color_base, label=f"{lbl_prefix} Full (C)" if idx == 0 else None)
                dom_x = [b["bytes_full"] / 1024.0 for b in b_sub if b["dominated_lpips"]]
                dom_y = [b["C"] for b in b_sub if b["dominated_lpips"]]
                if dom_x:
                    ax.scatter(dom_x, dom_y, marker="x", s=45, color="red", zorder=6, label="Dominated pt" if (idx == 0 and cfam == "E2_I3") else None)

            for sr, mk, col_acc in [(0.30, "^", "#377eb8"), (0.50, "s", "#984ea3")]:
                a_sub = sorted(
                    [
                        r for r in rows
                        if r["sample"] == sid and r["codec_family"] == cfam
                        and r["selector"] == "oracle_l2" and r["mode"] == "reuse_kv"
                        and abs(r["skip_ratio"] - sr) < 1e-3
                    ],
                    key=lambda x: x["bytes_accel"],
                )
                if a_sub:
                    ax.plot(
                        [r["bytes_accel"] / 1024.0 for r in a_sub],
                        [r["T"] for r in a_sub],
                        ls=":",
                        marker=mk,
                        ms=3.8,
                        lw=1.0,
                        color=col_acc if cfam == "E2_I3" else "#66a61e",
                        alpha=0.85,
                        label=f"{lbl_prefix} {int(sr*100)}% Skip (T)" if idx == 0 else None,
                    )

        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.25, lw=0.5)
        short_pg = pg.replace("occlusion_", "occ:").replace("periodic_", "").replace("pan_", "pan:").replace("static_", "").replace("linear_", "")
        ax.set_title(f"{sid}\n({short_pg})", fontsize=8.5)
        if idx // 6 == 2:
            ax.set_xlabel("Actual Bitstream (KB, log)")
        if idx % 6 == 0:
            ax.set_ylabel("LPIPS vs Raw Full V (↓)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("B1 Fig 1: Per-Sample Real Bitstream Size vs Total Perceptual Distortion (C & T, 18 Dev Videos)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "01_per_sample_rd_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "01_per_sample_rd_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: Attenuation Ratio rho (M/A) vs Actual Bitrate (E2_I3 vs LVC1 Mechanism Control) ---
    has_lvc1 = any(r["codec_family"] == "LVC1" for r in rows)
    ncols = 2 if has_lvc1 else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13.5 if has_lvc1 else 7.5, 5.2), sharey=True)
    if ncols == 1:
        axes = [axes]

    families_plot = [("E2_I3", "Primary E2 Neural Codec (I3_lambda16 / 128 / 1024)")]
    if has_lvc1:
        families_plot.append(("LVC1", "Monotonic Mechanism Control (LVC1 INT3 / 4 / 5 / 6)"))

    series_styles = [
        ("oracle_l2", "reuse_kv", 0.30, "#1f78b4", "o", "-", "Oracle-L2 + reuse_kv (30% skip)"),
        ("oracle_l2", "reuse_kv", 0.50, "#e31a1c", "s", "-", "Oracle-L2 + reuse_kv (50% skip)"),
        ("random", "reuse_kv", 0.30, "#33a02c", "^", "--", "Random + reuse_kv (30% skip)"),
        ("oracle_l2", "active_only", 0.30, "#ff7f00", "D", "-.", "Oracle-L2 + active_only (30% skip)"),
        ("S_delta", "step_skip", 0.30, "#6a3d9a", "v", ":", "E2.5 P3 S_delta (14 steps, n=6)"),
    ]

    for ax, (cfam, title) in zip(axes, families_plot):
        ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.7, label="No attenuation (rho = 1.0)")
        ax.axhline(0.5, color="gray", ls=":", lw=0.9, alpha=0.7, label="Strong attenuation (rho = 0.5)")

        # Individual per-sample trajectories for main 30% Oracle-L2
        for sid in samples_18:
            s_pts = sorted(
                [
                    r for r in rows
                    if r["sample"] == sid and r["codec_family"] == cfam
                    and r["selector"] == "oracle_l2" and r["mode"] == "reuse_kv"
                    and abs(r["skip_ratio"] - 0.30) < 1e-3 and r["rho"] is not None
                ],
                key=lambda x: x["kbps_accel"],
            )
            if len(s_pts) >= 2:
                ax.plot(
                    [x["kbps_accel"] for x in s_pts],
                    [x["rho"] for x in s_pts],
                    color="#1f78b4",
                    alpha=0.14,
                    lw=0.8,
                )

        # Group mean + 95% CI curves
        for sel, mode, sr, col, mk, ls, lbl in series_styles:
            gsub = sorted(
                [
                    g for g in group_rows
                    if g["codec_family"] == cfam and g["selector"] == sel
                    and g["mode"] == mode and abs(g["skip_ratio"] - sr) < 1e-3
                ],
                key=lambda x: x["kbps_accel_mean"],
            )
            if not gsub:
                continue
            xs = [g["kbps_accel_mean"] for g in gsub]
            ys = [g["rho_mean"] for g in gsub]
            yerr_lo = [g["rho_mean"] - g["rho_ci_low"] for g in gsub]
            yerr_hi = [g["rho_ci_high"] - g["rho_mean"] for g in gsub]
            ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], color=col, marker=mk, ls=ls, lw=1.8, ms=6, capsize=3.5, label=lbl)

        ax.set_xscale("log")
        ax.set_ylim(0.25, 2.25)
        ax.set_xlabel("Actual Bitrate (kbps, log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.28)
        if cfam == "E2_I3":
            ax.text(
                0.03, 0.95,
                "Note: y-axis clipped at 2.25; 3 rANS-overflow\noutliers reach rho = 2.89, 4.71, 7.03 (included in mean/CI)",
                transform=ax.transAxes, fontsize=7.5, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8dc", edgecolor="#d95f02", alpha=0.9),
            )
    axes[0].set_ylabel("Error Attenuation Ratio  rho = M / A  (LPIPS)")
    axes[-1].legend(loc="best", frameon=True)
    fig.suptitle("B1 Fig 2: Perceptual Error Attenuation Ratio (rho = M/A) vs Actual Measured Bitrate", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_rho_vs_bitrate.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "02_rho_vs_bitrate.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: Quality Loss (Delta = T - C & Total T) vs End-to-End Chain Time ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    codec_markers = {
        "I3_lambda16": "o",
        "I3_lambda128": "s",
        "I3_lambda1024": "^",
        "LVC1_INT3_none": "v",
        "LVC1_INT4_none": "D",
        "LVC1_INT5_none": "P",
        "LVC1_INT6_none": "*",
    }
    cfg_colors = {
        "full_0pct": "#222222",
        "oracle_l2_reuse_kv_30pct": "#1f78b4",
        "oracle_l2_reuse_kv_50pct": "#e31a1c",
        "random_reuse_kv_30pct": "#33a02c",
        "random_reuse_kv_50pct": "#b2df8a",
        "oracle_l2_active_only_30pct": "#ff7f00",
    }

    for lr in latency_rows:
        clbl = lr["config_label"]
        cname = lr["codec_config"]
        if clbl not in cfg_colors:
            continue
        x_sec = lr["total_chain_est_5Mbps_ideal_ms"] / 1000.0
        col = cfg_colors[clbl]
        mk = codec_markers.get(cname, "o")
        axes[0].scatter(x_sec, lr["Delta_lpips_mean"], color=col, marker=mk, s=58, alpha=0.9)
        axes[1].scatter(x_sec, lr["T_lpips_mean"], color=col, marker=mk, s=58, alpha=0.9)

    for th, ls_th in [(0.01, ":"), (0.02, "--"), (0.03, "-.")]:
        axes[0].axhline(th, color="crimson", ls=ls_th, lw=0.9, alpha=0.75, label=f"Threshold Delta = {th:.2f}")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("End-to-End Chain Latency @ 5 Mbps Est. (s, ideal 0-ms online router)")
    axes[0].set_ylabel("Fixed-Codec Extra Perceptual Cost  Delta = T - C  (LPIPS)")
    axes[0].set_title("Extra Perceptual Cost (Delta) vs User-Chain Latency")
    axes[0].grid(True, alpha=0.28)

    axes[1].set_xlabel("End-to-End Chain Latency @ 5 Mbps Est. (s, ideal 0-ms online router)")
    axes[1].set_ylabel("Total Perceptual Distortion  T = LPIPS(U_ac, V)  (↓)")
    axes[1].set_title("Total Perceptual Distortion (T) vs User-Chain Latency")
    axes[1].grid(True, alpha=0.28)

    # Custom legends for config color and codec marker
    from matplotlib.lines import Line2D
    h_cfg = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=k) for k, c in cfg_colors.items()]
    h_cod = [Line2D([0], [0], marker=m, color="gray", ls="None", markersize=7, label=k) for k, m in codec_markers.items() if any(x["codec_config"] == k for x in latency_rows)]
    axes[0].legend(loc="upper right", fontsize=7.5)
    axes[1].legend(handles=h_cfg + h_cod, loc="best", fontsize=7, ncol=2)

    fig.suptitle("B1 Fig 3: Quality-Latency Tradeoff (Measured DiT+Codec+VAE + Estimated 5 Mbps Transfer; Oracle Pre-Run Excluded)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_delta_speed_tradeoff.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "03_delta_speed_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 4: Scene Category × Acceleration/Codec Heatmap (rho and Delta) ---
    heat_cols = []
    for cname in ["I3_lambda16", "I3_lambda128", "I3_lambda1024", "LVC1_INT3_none", "LVC1_INT4_none", "LVC1_INT5_none", "LVC1_INT6_none"]:
        if any(r["codec_config"] == cname for r in rows):
            for sr in (0.30, 0.50):
                heat_cols.append((cname, sr))

    mat_rho = np.full((len(PROMPT_GROUP_ORDER), len(heat_cols)), np.nan)
    mat_delta = np.full((len(PROMPT_GROUP_ORDER), len(heat_cols)), np.nan)

    for gi, pg in enumerate(PROMPT_GROUP_ORDER):
        for ci, (cname, sr) in enumerate(heat_cols):
            sub = [
                r for r in rows
                if r["prompt_group"] == pg and r["codec_config"] == cname
                and r["selector"] == "oracle_l2" and r["mode"] == "reuse_kv"
                and abs(r["skip_ratio"] - sr) < 1e-3
            ]
            if sub:
                rhos = [x["rho"] for x in sub if x["rho"] is not None]
                if rhos:
                    mat_rho[gi, ci] = float(np.mean(rhos))
                mat_delta[gi, ci] = float(np.mean([x["Delta"] for x in sub]))

    fig, axes = plt.subplots(2, 1, figsize=(max(11, 0.9 * len(heat_cols)), 7.8), sharex=True)
    col_labels = [f"{c.replace('LVC1_', '').replace('_none', '')}\n{int(sr*100)}%" for c, sr in heat_cols]
    row_labels = [PROMPT_GROUP_LABELS[g] for g in PROMPT_GROUP_ORDER]

    im0 = axes[0].imshow(mat_rho, aspect="auto", cmap="YlGnBu_r", vmin=0.0, vmax=1.05)
    axes[0].set_yticks(range(len(row_labels)))
    axes[0].set_yticklabels(row_labels)
    axes[0].set_title("Mean Error Attenuation Ratio  rho = M / A  (Oracle-L2 + reuse_kv; lower = stronger Codec masking)")
    for i in range(mat_rho.shape[0]):
        for j in range(mat_rho.shape[1]):
            if np.isfinite(mat_rho[i, j]):
                axes[0].text(j, i, f"{mat_rho[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="black" if mat_rho[i, j] > 0.45 else "white")
    fig.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.02)

    vmax_d = max(0.05, float(np.nanmax(np.abs(mat_delta))))
    im1 = axes[1].imshow(mat_delta, aspect="auto", cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d)
    axes[1].set_yticks(range(len(row_labels)))
    axes[1].set_yticklabels(row_labels)
    axes[1].set_xticks(range(len(col_labels)))
    axes[1].set_xticklabels(col_labels, rotation=25, ha="right")
    axes[1].set_title("Mean Extra Perceptual Distortion  Delta = T - C  (LPIPS; ≤ 0.02 target)")
    for i in range(mat_delta.shape[0]):
        for j in range(mat_delta.shape[1]):
            if np.isfinite(mat_delta[i, j]):
                axes[1].text(j, i, f"{mat_delta[i, j]:+.3f}", ha="center", va="center", fontsize=7.2)
    fig.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.02)

    fig.suptitle("B1 Fig 4: Scene Category × Codec Operating Point × Skip Ratio Error Heatmaps", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_scene_accel_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "04_scene_accel_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def add_banner(frames_rgb: np.ndarray, title: str, subtitle: str = "", bar_h: int = 44) -> np.ndarray:
    t_len, h, w, _ = frames_rgb.shape
    out = np.zeros((t_len, h + bar_h, w, 3), dtype=np.uint8)
    out[:, bar_h:, :, :] = frames_rgb
    banner = Image.new("RGB", (w, bar_h), (20, 22, 28))
    draw = ImageDraw.Draw(banner)
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font_main = ImageFont.load_default()
        font_sub = ImageFont.load_default()
    draw.text((10, 3), title, fill=(255, 255, 255), font=font_main)
    if subtitle:
        draw.text((10, 24), subtitle, fill=(185, 225, 255), font=font_sub)
    out[:, :bar_h, :, :] = np.asarray(banner, dtype=np.uint8)[None]
    return out


def write_mp4(frames_rgb: np.ndarray, path: Path, fps: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_rgb.shape
    if h % 2 != 0:
        frames_rgb = np.pad(frames_rgb, ((0, 0), (0, 1), (0, 0), (0, 0)))
        h += 1
    if w % 2 != 0:
        frames_rgb = np.pad(frames_rgb, ((0, 0), (0, 0), (0, 1), (0, 0)))
        w += 1
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0", "-c:v", "libx264", "-crf", "14", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ],
        input=frames_rgb.tobytes(),
        check=True,
    )


def export_four_panel_videos_and_fig5(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Export pre-registered 4-panel (V | V_a / U_c | U_ac) MP4s and Fig 5 keyframe sheet."""
    vis_dir = B1_ROOT / "visuals"
    fig_dir = B1_ROOT / "figures"
    vis_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Pre-fixed selection rule on primary B1-A candidate: Oracle-L2 + reuse_kv 30% at I3_lambda128
    # (and also render LVC1_INT4_none if available so high-quality Codec behavior is directly visible!)
    ref_sub = sorted(
        [
            r for r in rows
            if r["codec_config"] == "I3_lambda128"
            and r["selector"] == "oracle_l2" and r["mode"] == "reuse_kv"
            and abs(r["skip_ratio"] - 0.30) < 1e-3
        ],
        key=lambda x: x["Delta"],
    )
    if not ref_sub:
        return {}

    best_row = ref_sub[0]
    median_row = ref_sub[len(ref_sub) // 2]
    worst_row = ref_sub[-1]
    threshold_failures = [r["sample"] for r in ref_sub if r["Delta"] > 0.02]

    # Also check LVC1_INT4_none threshold failures (> 0.02) if present
    lvc_sub = sorted(
        [
            r for r in rows
            if r["codec_config"] == "LVC1_INT4_none"
            and r["selector"] == "oracle_l2" and r["mode"] == "reuse_kv"
            and abs(r["skip_ratio"] - 0.30) < 1e-3
        ],
        key=lambda x: x["Delta"],
    )
    lvc_failures = [r["sample"] for r in lvc_sub if r["Delta"] > 0.02]

    # Union of best, median, worst, and all threshold-failure samples!
    ordered_cases: List[Tuple[str, str]] = []
    seen = set()
    for role_lbl, s in [
        ("best", best_row["sample"]),
        ("median", median_row["sample"]),
        ("worst", worst_row["sample"]),
    ] + [("thresh_fail_e2", s) for s in threshold_failures] + [("thresh_fail_lvc1", s) for s in lvc_failures]:
        if s not in seen:
            ordered_cases.append((role_lbl, s))
            seen.add(s)

    codecs_to_render = ["I3_lambda128"]
    if lvc_sub:
        codecs_to_render.append("LVC1_INT4_none")

    by_key = {(r["sample"], r["codec_config"], round(r["skip_ratio"], 2)): r for r in rows if r["selector"] == "oracle_l2" and r["mode"] == "reuse_kv"}

    exported_mp4s = []
    fig5_strips = []

    for role_lbl, sid in ordered_cases:
        for cname in codecs_to_render:
            for sr in (0.30, 0.50):
                if (sid, cname, sr) not in by_key:
                    continue
                r = by_key[(sid, cname, sr)]
                atag = f"oracle_l2__reuse_kv__skip{int(sr*100)}__start10"
                v_rgb = np.load(B1_ROOT / "results/exported" / sid / "step1_full/rgb.npy")
                va_rgb = np.load(B1_ROOT / "results/exported" / sid / atag / "rgb.npy")
                uc_rgb = np.load(B1_ROOT / "results/codec_cache" / sid / f"step1_full__{cname}/u_rgb.npy")
                uac_rgb = np.load(B1_ROOT / "results/codec_cache" / sid / f"{atag}__{cname}/u_rgb.npy")

                p00 = add_banner(v_rgb, f"V: Full 20-step Raw ({sid}, {role_lbl})", f"Prompt group: {r['prompt_group']} | Uncompressed Ref")
                p01 = add_banner(va_rgb, f"V_a: {int(sr*100)}% Skip Raw (Oracle-L2 + reuse_kv)", f"A = LPIPS(V_a, V) = {r['A']:.4f} | PSNR-Y = {r['A_psnr_y']:.2f} dB")
                p10 = add_banner(uc_rgb, f"U_c: Full + {cname}", f"C = LPIPS(U_c, V) = {r['C']:.4f} | PSNR-Y = {r['C_psnr_y']:.2f} dB | {r['bytes_full']} B")
                rho_s = f"{r['rho']:.3f}" if r["rho"] is not None else "NA"
                p11 = add_banner(
                    uac_rgb,
                    f"U_ac: {int(sr*100)}% Skip + {cname}",
                    f"T={r['T']:.4f} | M={r['M']:.4f} | rho={rho_s} | Delta={r['Delta']:+.4f} | {r['bytes_accel']} B",
                )

                pad = 6
                th, tw = p00.shape[1], p00.shape[2]
                grid = np.full((17, 2 * th + pad, 2 * tw + pad, 3), 14, dtype=np.uint8)
                grid[:, :th, :tw] = p00
                grid[:, :th, tw + pad :] = p01
                grid[:, th + pad :, :tw] = p10
                grid[:, th + pad :, tw + pad :] = p11

                mp4_name = f"{role_lbl}__{sid}__{cname}__skip{int(sr*100)}_4panel.mp4"
                mp4_path = vis_dir / mp4_name
                if not mp4_path.exists():
                    write_mp4(grid, mp4_path, fps=8)
                exported_mp4s.append(str(mp4_path))

                # Collect best, median, worst @ 30% skip for Fig 5 static frame-09 comparison sheet
                if role_lbl in ("best", "median", "worst") and abs(sr - 0.30) < 1e-3:
                    # Downsample frame 9 (idx 8) by 2x for crisp compact static figure
                    f9 = Image.fromarray(grid[8])
                    f9_small = f9.resize((f9.width // 2, f9.height // 2), Image.Resampling.LANCZOS)
                    fig5_strips.append((f"{role_lbl.upper()}: {sid} ({cname}, 30% skip)", np.asarray(f9_small)))

    if fig5_strips:
        n_panels = len(fig5_strips)
        ncols = 2 if n_panels > 3 else 1
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(7.6 * ncols, 4.9 * nrows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (ttl, arr) in zip(axes_flat, fig5_strips):
            ax.imshow(arr)
            ax.set_title(ttl, fontsize=9.5, fontweight="bold", pad=6)
            ax.axis("off")
        for ax in axes_flat[len(fig5_strips) :]:
            ax.axis("off")
        fig.suptitle("B1 Fig 5: Pre-Registered Best / Median / Worst 4-Panel Comparisons (Frame 9; Display Only)", y=0.995, fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.975])
        fig.savefig(fig_dir / "05_case_study_four_panel.png", dpi=250, bbox_inches="tight")
        fig.savefig(fig_dir / "05_case_study_four_panel.pdf", bbox_inches="tight")
        plt.close(fig)

    selection_meta = dict(
        selection_rule="Pre-fixed on Oracle-L2 + reuse_kv 30% at I3_lambda128 (sorted by Delta = T - C): best, median, worst, plus all samples with Delta > 0.02 on I3_lambda128 or LVC1_INT4_none.",
        best_sample=best_row["sample"],
        median_sample=median_row["sample"],
        worst_sample=worst_row["sample"],
        threshold_failures_e2_i3_128=threshold_failures,
        threshold_failures_lvc1_int4=lvc_failures,
        rendered_cases=ordered_cases,
        exported_mp4_count=len(exported_mp4s),
        exported_mp4s=exported_mp4s,
        display_isolation_note="All MP4s and PNGs are strictly display-only and never used as metric inputs.",
    )
    save_json(B1_ROOT / "results/selected_visual_cases.json", selection_meta)
    return selection_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()

    rows = load_all_pair_dicts()
    baselines = load_baselines_csv()
    stats = compute_group_summaries_and_tests(rows, baselines)
    latency_rows = build_latency_chain_table(rows, baselines)
    plot_all_figures(rows, baselines, stats["group_rows"], latency_rows)
    vis_meta = {} if args.skip_videos else export_four_panel_videos_and_fig5(rows)

    full_summary = dict(
        bootstrap_iterations=BOOTSTRAP_ITERS,
        bootstrap_seed=BOOTSTRAP_SEED,
        total_pair_rows=len(rows),
        total_baseline_rows=len(baselines),
        group_summaries=stats["group_rows"],
        paired_tests=stats["paired_tests"],
        visual_cases=vis_meta,
    )
    save_json(B1_ROOT / "results/b1_summary_stats.json", full_summary)
    print(
        f"[Summarize B1 Done] groups={len(stats['group_rows'])}, paired_tests={len(stats['paired_tests'])}, "
        f"figures=5 suites, visual_mp4s={vis_meta.get('exported_mp4_count', 0)}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
