"""B1-B Error Mechanism Decomposition across 5 Axes:
  1. Scene & Motion ROI (fixed 256x256 crops + feathered common-V-background composite + pixel masks, frozen from V)
  2. Spatial Frequency Bands (2D FFT low/high residual energy attenuation + Gaussian low/high-pass residual MSE)
  3. Temporal Trajectory & Peak/Occlusion Frames (frames 1/9/17, peak 3-frame window, frame-diff flicker)
  4. Codec Bitstream & Latent Channel Anomalies (main/hyper/header bytes, per-channel MSE amplification & outliers)
  5. Selector & Context Mechanism Retention (Oracle-L2 vs Random, reuse_kv vs active_only across Codec points)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b1 import (
    B1QualityEvaluator,
    B1_ROOT,
    E2_5_ROOT,
    LATENT_SHAPE,
    VIDEO_FRAMES,
    VIDEO_H,
    VIDEO_W,
    load_dev_records,
    save_csv,
    save_json,
)

CROP_SIZE = 256


def compute_frozen_roi_for_video(v_rgb: np.ndarray) -> Dict[str, Any]:
    """Construct motion and background ROIs strictly from full uncompressed reference V (17, 480, 832, 3)."""
    v_f = v_rgb.astype(np.float32) / 255.0
    # Per-pixel temporal L2 frame-difference energy averaged across 16 transitions
    diff_energy = np.mean(np.linalg.norm(v_f[1:] - v_f[:-1], axis=-1), axis=0)  # (480, 832)

    # Integral-sum / sliding window search on stride-16 grid for 256x256 motion & background crops
    best_motion_score = -1.0
    best_motion_box = (0, CROP_SIZE, 0, CROP_SIZE)
    candidates: List[Tuple[float, Tuple[int, int, int, int]]] = []

    ys = list(range(0, VIDEO_H - CROP_SIZE + 1, 16))
    if ys[-1] != VIDEO_H - CROP_SIZE:
        ys.append(VIDEO_H - CROP_SIZE)
    xs = list(range(0, VIDEO_W - CROP_SIZE + 1, 16))
    if xs[-1] != VIDEO_W - CROP_SIZE:
        xs.append(VIDEO_W - CROP_SIZE)

    for y0 in ys:
        for x0 in xs:
            sc = float(np.mean(diff_energy[y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE]))
            box = (y0, y0 + CROP_SIZE, x0, x0 + CROP_SIZE)
            candidates.append((sc, box))
            if sc > best_motion_score:
                best_motion_score = sc
                best_motion_box = box

    # Find lowest-motion 256x256 crop that does not overlap best_motion_box (fallback to minimal overlap)
    my0, my1, mx0, mx1 = best_motion_box
    non_overlap = [
        (sc, b)
        for sc, b in candidates
        if (b[1] <= my0 or b[0] >= my1 or b[3] <= mx0 or b[2] >= mx1)
    ]
    if non_overlap:
        bg_score, best_bg_box = min(non_overlap, key=lambda x: x[0])
    else:
        bg_score, best_bg_box = min(candidates, key=lambda x: x[0])

    # Pixel-level top-20% motion mask and bottom-50% static mask + smooth feathered alpha for common-V compositing
    q80 = float(np.quantile(diff_energy, 0.80))
    q50 = float(np.quantile(diff_energy, 0.50))
    top20_mask = diff_energy >= q80
    bot50_mask = diff_energy <= q50
    feathered_alpha = ndi.gaussian_filter(top20_mask.astype(np.float32), sigma=5.0)

    return dict(
        diff_energy=diff_energy,
        motion_box=best_motion_box,
        motion_box_energy=best_motion_score,
        bg_box=best_bg_box,
        bg_box_energy=float(bg_score),
        crop_area_fraction=float((CROP_SIZE * CROP_SIZE) / (VIDEO_H * VIDEO_W)),
        top20_mask=top20_mask,
        top20_area_fraction=float(np.mean(top20_mask)),
        bot50_mask=bot50_mask,
        bot50_area_fraction=float(np.mean(bot50_mask)),
        feathered_alpha=feathered_alpha,
    )


@torch.no_grad()
def batch_lpips_mean(lpips_fn, ref_rgb: np.ndarray, img_rgb: np.ndarray, device: str = "cuda") -> float:
    """Compute 17-frame mean AlexNet LPIPS on arbitrary (17, H, W, 3) uint8/float [0,255] arrays in one GPU batch."""
    a = torch.from_numpy(np.ascontiguousarray(ref_rgb)).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1.0
    b = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1.0
    return float(lpips_fn(a, b).mean().item())


def build_freq_masks(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    fr = np.sqrt(fy ** 2 + fx ** 2)
    return (fr > 0.125), (fr > 0.25)


def spatial_freq_stats(res: np.ndarray, hf_mask_125: np.ndarray, hf_mask_250: np.ndarray) -> Dict[str, float]:
    """Compute 2D spatial FFT band energies and Gaussian low/high-pass residual MSE on (17, H, W, 3) float32."""
    # FFT over H, W axes=(1, 2)
    spec = np.abs(np.fft.fft2(res, axes=(1, 2), norm="ortho")) ** 2  # (17, H, W, 3)
    total_e = float(np.mean(spec))
    hf125_e = float(np.sum(spec[:, hf_mask_125, :]) / spec.size)
    lf125_e = max(total_e - hf125_e, 0.0)
    hf250_e = float(np.sum(spec[:, hf_mask_250, :]) / spec.size)
    lf250_e = max(total_e - hf250_e, 0.0)

    # Spatial Gaussian low-pass (sigma=2.0 px on H, W) vs high-pass residual MSE
    lp = ndi.gaussian_filter(res, sigma=(0.0, 2.0, 2.0, 0.0))
    hp = res - lp
    lp_mse = float(np.mean(lp ** 2))
    hp_mse = float(np.mean(hp ** 2))

    return dict(
        total_mse=float(np.mean(res ** 2)),
        lf125_energy=lf125_e,
        hf125_energy=hf125_e,
        hf125_frac=float(hf125_e / max(total_e, 1e-15)),
        lf250_energy=lf250_e,
        hf250_energy=hf250_e,
        hf250_frac=float(hf250_e / max(total_e, 1e-15)),
        gauss_lp_mse=lp_mse,
        gauss_hp_mse=hp_mse,
    )


def load_full_and_accel_arrays(sample: str, full_tag: str, accel_tag: str):
    exp_root = B1_ROOT / "results/exported" / sample
    v_rgb = np.load(exp_root / full_tag / "rgb.npy")
    va_rgb = np.load(exp_root / accel_tag / "rgb.npy")
    if full_tag == "e25_full":
        zf_path = E2_5_ROOT / "results/trajectories" / sample / "final_latent.pt"
    else:
        zf_path = exp_root / full_tag / "final_latent.pt"
    z_f = torch.load(zf_path, map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE).numpy()
    z_a = torch.load(exp_root / accel_tag / "final_latent.pt", map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE).numpy()
    return z_f, v_rgb, z_a, va_rgb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.set_num_threads(4)
    evaluator = B1QualityEvaluator(vae=None, device=args.device)
    lpips_fn = evaluator.lpips_fn

    pair_files = sorted((B1_ROOT / "results/pair_cache").glob("*/PAIR__*.json"))
    if not pair_files:
        raise RuntimeError("No evaluated pairs found in results/pair_cache/. Run evaluate_codec_pairs.py first.")

    per_frame_store = json.loads((B1_ROOT / "results/b1_per_frame_metrics.json").read_text())
    hf_mask_125, hf_mask_250 = build_freq_masks(VIDEO_H, VIDEO_W)

    # Precompute frozen ROIs for every (sample, full_tag) purely from V
    roi_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    frozen_roi_json: Dict[str, Any] = {}

    # Cache pre-codec (V_a vs V) ROI & frequency stats so they aren't recomputed across codecs
    pre_roi_cache: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    pre_freq_cache: Dict[Tuple[str, str, str], Dict[str, float]] = {}

    roi_rows: List[Dict[str, Any]] = []
    freq_rows: List[Dict[str, Any]] = []
    temporal_rows: List[Dict[str, Any]] = []
    codec_ch_rows: List[Dict[str, Any]] = []

    pairs_loaded: List[Dict[str, Any]] = []
    for pf in pair_files:
        pairs_loaded.append(json.loads(pf.read_text()))

    pairs_loaded.sort(key=lambda x: (x["sample"], x["full_tag"], x["accel_tag"], x["codec_family"], x["codec_config"]))

    cur_arrays_key: Optional[Tuple[str, str, str]] = None
    cur_arrays: Any = None

    for p in pairs_loaded:
        sid = p["sample"]
        ftag = p["full_tag"]
        atag = p["accel_tag"]
        cname = p["codec_config"]
        cfam = p["codec_family"]

        arr_key = (sid, ftag, atag)
        if cur_arrays_key != arr_key:
            cur_arrays = load_full_and_accel_arrays(sid, ftag, atag)
            cur_arrays_key = arr_key
        z_f, v_rgb, z_a, va_rgb = cur_arrays

        if (sid, ftag) not in roi_cache:
            roi_info = compute_frozen_roi_for_video(v_rgb)
            roi_cache[(sid, ftag)] = roi_info
            frozen_roi_json[f"{sid}__{ftag}"] = dict(
                sample=sid,
                full_tag=ftag,
                prompt_group=p["prompt_group"],
                motion_box=list(roi_info["motion_box"]),
                motion_box_energy=roi_info["motion_box_energy"],
                bg_box=list(roi_info["bg_box"]),
                bg_box_energy=roi_info["bg_box_energy"],
                crop_size=CROP_SIZE,
                crop_area_fraction=roi_info["crop_area_fraction"],
                top20_area_fraction=roi_info["top20_area_fraction"],
                bot50_area_fraction=roi_info["bot50_area_fraction"],
                limitation_note="Fixed temporal frame-difference energy on V; cannot separate camera pan from object motion.",
            )
        roi = roi_cache[(sid, ftag)]
        my0, my1, mx0, mx1 = roi["motion_box"]
        by0, by1, bx0, bx1 = roi["bg_box"]
        alpha = roi["feathered_alpha"][None, :, :, None]  # (1, H, W, 1)

        if arr_key not in pre_roi_cache:
            a_mot_lp = batch_lpips_mean(lpips_fn, v_rgb[:, my0:my1, mx0:mx1], va_rgb[:, my0:my1, mx0:mx1], args.device)
            a_bg_lp = batch_lpips_mean(lpips_fn, v_rgb[:, by0:by1, bx0:bx1], va_rgb[:, by0:by1, bx0:bx1], args.device)
            va_comp = alpha * va_rgb.astype(np.float32) + (1.0 - alpha) * v_rgb.astype(np.float32)
            a_comp_lp = batch_lpips_mean(lpips_fn, v_rgb, va_comp, args.device)
            res_pre_px = ((va_rgb.astype(np.float32) - v_rgb.astype(np.float32)) / 255.0) ** 2
            res_pre_map = np.mean(res_pre_px, axis=(0, 3))
            pre_roi_cache[arr_key] = dict(
                A_motion_crop_lpips=a_mot_lp,
                A_bg_crop_lpips=a_bg_lp,
                A_feathered_motion_lpips=a_comp_lp,
                A_top20_mse=float(np.mean(res_pre_map[roi["top20_mask"]])),
                A_bot50_mse=float(np.mean(res_pre_map[roi["bot50_mask"]])),
            )
            pre_freq_cache[arr_key] = spatial_freq_stats(
                (va_rgb.astype(np.float32) - v_rgb.astype(np.float32)) / 255.0,
                hf_mask_125,
                hf_mask_250,
            )

        pre_r = pre_roi_cache[arr_key]
        pre_f = pre_freq_cache[arr_key]

        c_cache_dir = B1_ROOT / "results/codec_cache" / sid / f"{ftag}__{cname}"
        ac_cache_dir = B1_ROOT / "results/codec_cache" / sid / f"{atag}__{cname}"
        u_c_rgb = np.load(c_cache_dir / "u_rgb.npy")
        u_ac_rgb = np.load(ac_cache_dir / "u_rgb.npy")
        rec_c_z = np.load(c_cache_dir / "rec_latent.npy")
        rec_ac_z = np.load(ac_cache_dir / "rec_latent.npy")

        # --- Axis 1: Scene & Motion ROI ---
        c_mot_lp = batch_lpips_mean(lpips_fn, v_rgb[:, my0:my1, mx0:mx1], u_c_rgb[:, my0:my1, mx0:mx1], args.device)
        c_bg_lp = batch_lpips_mean(lpips_fn, v_rgb[:, by0:by1, bx0:bx1], u_c_rgb[:, by0:by1, bx0:bx1], args.device)
        m_mot_lp = batch_lpips_mean(lpips_fn, u_c_rgb[:, my0:my1, mx0:mx1], u_ac_rgb[:, my0:my1, mx0:mx1], args.device)
        m_bg_lp = batch_lpips_mean(lpips_fn, u_c_rgb[:, by0:by1, bx0:bx1], u_ac_rgb[:, by0:by1, bx0:bx1], args.device)
        t_mot_lp = batch_lpips_mean(lpips_fn, v_rgb[:, my0:my1, mx0:mx1], u_ac_rgb[:, my0:my1, mx0:mx1], args.device)
        t_bg_lp = batch_lpips_mean(lpips_fn, v_rgb[:, by0:by1, bx0:bx1], u_ac_rgb[:, by0:by1, bx0:bx1], args.device)

        uc_comp = alpha * u_c_rgb.astype(np.float32) + (1.0 - alpha) * v_rgb.astype(np.float32)
        uac_comp = alpha * u_ac_rgb.astype(np.float32) + (1.0 - alpha) * v_rgb.astype(np.float32)
        m_comp_lp = batch_lpips_mean(lpips_fn, uc_comp, uac_comp, args.device)

        res_post_map = np.mean(((u_ac_rgb.astype(np.float32) - u_c_rgb.astype(np.float32)) / 255.0) ** 2, axis=(0, 3))
        m_top20_mse = float(np.mean(res_post_map[roi["top20_mask"]]))
        m_bot50_mse = float(np.mean(res_post_map[roi["bot50_mask"]]))

        roi_rows.append(
            dict(
                sample=sid,
                prompt_group=p["prompt_group"],
                stage=p["stage"],
                selector=p["selector"],
                mode=p["mode"],
                skip_ratio=p["skip_ratio"],
                codec_family=cfam,
                codec_config=cname,
                A_motion_crop=pre_r["A_motion_crop_lpips"],
                C_motion_crop=c_mot_lp,
                M_motion_crop=m_mot_lp,
                T_motion_crop=t_mot_lp,
                rho_motion_crop=float(m_mot_lp / pre_r["A_motion_crop_lpips"]) if pre_r["A_motion_crop_lpips"] > 1e-6 else None,
                Delta_motion_crop=float(t_mot_lp - c_mot_lp),
                A_bg_crop=pre_r["A_bg_crop_lpips"],
                C_bg_crop=c_bg_lp,
                M_bg_crop=m_bg_lp,
                T_bg_crop=t_bg_lp,
                rho_bg_crop=float(m_bg_lp / pre_r["A_bg_crop_lpips"]) if pre_r["A_bg_crop_lpips"] > 1e-6 else None,
                Delta_bg_crop=float(t_bg_lp - c_bg_lp),
                A_feathered_motion=pre_r["A_feathered_motion_lpips"],
                M_feathered_motion=m_comp_lp,
                rho_feathered_motion=float(m_comp_lp / pre_r["A_feathered_motion_lpips"]) if pre_r["A_feathered_motion_lpips"] > 1e-6 else None,
                top20_mse_atten=float(m_top20_mse / max(pre_r["A_top20_mse"], 1e-12)),
                bot50_mse_atten=float(m_bot50_mse / max(pre_r["A_bot50_mse"], 1e-12)),
            )
        )

        # --- Axis 2: Spatial Frequency ---
        post_f = spatial_freq_stats(
            (u_ac_rgb.astype(np.float32) - u_c_rgb.astype(np.float32)) / 255.0,
            hf_mask_125,
            hf_mask_250,
        )
        codec_f = spatial_freq_stats(
            (u_c_rgb.astype(np.float32) - v_rgb.astype(np.float32)) / 255.0,
            hf_mask_125,
            hf_mask_250,
        )
        freq_rows.append(
            dict(
                sample=sid,
                prompt_group=p["prompt_group"],
                stage=p["stage"],
                selector=p["selector"],
                mode=p["mode"],
                skip_ratio=p["skip_ratio"],
                codec_family=cfam,
                codec_config=cname,
                pre_lf125_energy=pre_f["lf125_energy"],
                pre_hf125_energy=pre_f["hf125_energy"],
                pre_hf125_frac=pre_f["hf125_frac"],
                post_lf125_energy=post_f["lf125_energy"],
                post_hf125_energy=post_f["hf125_energy"],
                post_hf125_frac=post_f["hf125_frac"],
                atten_lf125_ratio=float(post_f["lf125_energy"] / max(pre_f["lf125_energy"], 1e-15)),
                atten_hf125_ratio=float(post_f["hf125_energy"] / max(pre_f["hf125_energy"], 1e-15)),
                atten_lf250_ratio=float(post_f["lf250_energy"] / max(pre_f["lf250_energy"], 1e-15)),
                atten_hf250_ratio=float(post_f["hf250_energy"] / max(pre_f["hf250_energy"], 1e-15)),
                gauss_lp_mse_atten=float(post_f["gauss_lp_mse"] / max(pre_f["gauss_lp_mse"], 1e-15)),
                gauss_hp_mse_atten=float(post_f["gauss_hp_mse"] / max(pre_f["gauss_hp_mse"], 1e-15)),
                codec_only_hf125_frac=codec_f["hf125_frac"],
            )
        )

        # --- Axis 3: Temporal & Peak Frames ---
        pf_key = f"{sid}__{atag}__{cname}"
        pf_data = per_frame_store[pf_key]
        a_fr = np.array(pf_data["A_lpips"], dtype=np.float64)
        c_fr = np.array(pf_data["C_lpips"], dtype=np.float64)
        m_fr = np.array(pf_data["M_lpips"], dtype=np.float64)
        t_fr = np.array(pf_data["T_lpips"], dtype=np.float64)
        d_fr = t_fr - c_fr

        peak_a_idx = int(np.argmax(a_fr))
        w0 = max(0, peak_a_idx - 1)
        w1 = min(VIDEO_FRAMES, peak_a_idx + 2)
        peak_win_a = float(np.mean(a_fr[w0:w1]))
        peak_win_m = float(np.mean(m_fr[w0:w1]))
        peak_win_delta = float(np.mean(d_fr[w0:w1]))

        temporal_rows.append(
            dict(
                sample=sid,
                prompt_group=p["prompt_group"],
                stage=p["stage"],
                selector=p["selector"],
                mode=p["mode"],
                skip_ratio=p["skip_ratio"],
                codec_family=cfam,
                codec_config=cname,
                A_f01=float(a_fr[0]),
                A_f09=float(a_fr[8]),
                A_f17=float(a_fr[16]),
                M_f01=float(m_fr[0]),
                M_f09=float(m_fr[8]),
                M_f17=float(m_fr[16]),
                Delta_f01=float(d_fr[0]),
                Delta_f09=float(d_fr[8]),
                Delta_f17=float(d_fr[16]),
                peak_A_frame=peak_a_idx + 1,
                peak_A_val=float(a_fr[peak_a_idx]),
                peak_A_window_rho=float(peak_win_m / peak_win_a) if peak_win_a > 1e-6 else None,
                peak_A_window_Delta=peak_win_delta,
                worst_T_frame=int(np.argmax(t_fr)) + 1,
                worst_T_val=float(np.max(t_fr)),
                worst_Delta_frame=int(np.argmax(d_fr)) + 1,
                worst_Delta_val=float(np.max(d_fr)),
                temporal_error_A=p["temporal_error_A"],
                temporal_error_C=p["temporal_error_C"],
                temporal_error_M=p["temporal_error_M"],
                temporal_error_T=p["temporal_error"],
                temporal_atten_ratio=float(p["temporal_error_M"] / max(p["temporal_error_A"], 1e-12)),
                temporal_delta=p["temporal_delta"],
            )
        )

        # --- Axis 4: Codec Bitstream & Latent Channel Anomaly ---
        ch_mse_pre = np.array([float(np.mean((z_a[0, c] - z_f[0, c]) ** 2)) for c in range(16)])
        ch_mse_post = np.array([float(np.mean((rec_ac_z[0, c] - rec_c_z[0, c]) ** 2)) for c in range(16)])
        ch_amp = ch_mse_post / np.maximum(ch_mse_pre, 1e-12)
        worst_ch = int(np.argmax(ch_amp))

        codec_ch_rows.append(
            dict(
                sample=sid,
                prompt_group=p["prompt_group"],
                stage=p["stage"],
                selector=p["selector"],
                mode=p["mode"],
                skip_ratio=p["skip_ratio"],
                codec_family=cfam,
                codec_config=cname,
                bytes_full=p["bytes_full"],
                bytes_accel=p["bytes_accel"],
                byte_ratio=p["byte_ratio_accel_over_full"],
                main_byte_ratio=float(p["main_bytes_accel"] / max(p["main_bytes_full"], 1)),
                hyper_byte_ratio=float(p["hyper_bytes_accel"] / max(p["hyper_bytes_full"], 1)) if p["hyper_bytes_full"] > 0 else None,
                latent_mse_A=p["latent_mse_A"],
                latent_mse_C=p["latent_mse_C"],
                latent_mse_M=p["latent_mse_M"],
                latent_mse_T=p["latent_mse_T"],
                latent_mse_accel_self=p["latent_mse_accel_self"],
                latent_atten_ratio=float(p["latent_mse_M"] / max(p["latent_mse_A"], 1e-12)),
                latent_self_mse_ratio=float(p["latent_mse_accel_self"] / max(p["latent_mse_C"], 1e-12)),
                max_abs_z_full=float(np.max(np.abs(z_f))),
                max_abs_z_accel=float(np.max(np.abs(z_a))),
                std_ratio_z_accel_over_full=float(np.std(z_a) / max(np.std(z_f), 1e-12)),
                worst_amp_channel=worst_ch,
                worst_amp_channel_ratio=float(ch_amp[worst_ch]),
                median_channel_amp_ratio=float(np.median(ch_amp)),
            )
        )

    # --- Axis 5: Selector & Context Retention ---
    by_key: Dict[Tuple[str, str, str, float, str], Dict[str, Any]] = {}
    for p in pairs_loaded:
        by_key[(p["sample"], p["selector"], p["mode"], round(p["skip_ratio"], 2), p["codec_config"])] = p

    selector_rows: List[Dict[str, Any]] = []
    samples_all = sorted({p["sample"] for p in pairs_loaded})
    codecs_all = sorted({(p["codec_family"], p["codec_config"]) for p in pairs_loaded})

    for sid in samples_all:
        for cfam, cname in codecs_all:
            # 1. Random vs Oracle-L2 (reuse_kv, 30% and 50%)
            for sr in (0.30, 0.50):
                k_ora = (sid, "oracle_l2", "reuse_kv", sr, cname)
                k_rnd = (sid, "random", "reuse_kv", sr, cname)
                if k_ora in by_key and k_rnd in by_key:
                    po = by_key[k_ora]
                    pr = by_key[k_rnd]
                    diff_a = float(pr["A"] - po["A"])
                    diff_m_vs_uc = float(pr["M"] - po["M"])
                    diff_t = float(pr["T"] - po["T"])
                    selector_rows.append(
                        dict(
                            comparison="random_minus_oracle_l2_reuse_kv",
                            sample=sid,
                            prompt_group=po["prompt_group"],
                            skip_ratio=sr,
                            codec_family=cfam,
                            codec_config=cname,
                            A_ref=po["A"],
                            A_cmp=pr["A"],
                            diff_A=diff_a,
                            M_ref=po["M"],
                            M_cmp=pr["M"],
                            diff_M=diff_m_vs_uc,
                            T_ref=po["T"],
                            T_cmp=pr["T"],
                            diff_T=diff_t,
                            advantage_retention_T_over_A=float(diff_t / diff_a) if abs(diff_a) > 1e-6 else None,
                            bytes_ref=po["bytes_accel"],
                            bytes_cmp=pr["bytes_accel"],
                        )
                    )
            # 2. active_only vs reuse_kv (Oracle-L2, 30%)
            k_kv = (sid, "oracle_l2", "reuse_kv", 0.30, cname)
            k_ao = (sid, "oracle_l2", "active_only", 0.30, cname)
            if k_kv in by_key and k_ao in by_key:
                pkv = by_key[k_kv]
                pao = by_key[k_ao]
                diff_a = float(pao["A"] - pkv["A"])
                diff_m = float(pao["M"] - pkv["M"])
                diff_t = float(pao["T"] - pkv["T"])
                selector_rows.append(
                    dict(
                        comparison="active_only_minus_reuse_kv_oracle_l2_30",
                        sample=sid,
                        prompt_group=pkv["prompt_group"],
                        skip_ratio=0.30,
                        codec_family=cfam,
                        codec_config=cname,
                        A_ref=pkv["A"],
                        A_cmp=pao["A"],
                        diff_A=diff_a,
                        M_ref=pkv["M"],
                        M_cmp=pao["M"],
                        diff_M=diff_m,
                        T_ref=pkv["T"],
                        T_cmp=pao["T"],
                        diff_T=diff_t,
                        advantage_retention_T_over_A=float(diff_t / diff_a) if abs(diff_a) > 1e-6 else None,
                        bytes_ref=pkv["bytes_accel"],
                        bytes_cmp=pao["bytes_accel"],
                    )
                )

    save_json(B1_ROOT / "results/frozen_roi_definitions.json", frozen_roi_json)
    save_csv(B1_ROOT / "results/diag_roi.csv", roi_rows)
    save_csv(B1_ROOT / "results/diag_frequency.csv", freq_rows)
    save_csv(B1_ROOT / "results/diag_temporal_frames.csv", temporal_rows)
    save_csv(B1_ROOT / "results/diag_codec_channels.csv", codec_ch_rows)
    save_csv(B1_ROOT / "results/diag_selector_retention.csv", selector_rows)

    print(
        f"[Diagnose Done] ROI rows={len(roi_rows)}, Frequency rows={len(freq_rows)}, "
        f"Temporal rows={len(temporal_rows)}, Codec/Channel rows={len(codec_ch_rows)}, "
        f"Selector/Context rows={len(selector_rows)}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
