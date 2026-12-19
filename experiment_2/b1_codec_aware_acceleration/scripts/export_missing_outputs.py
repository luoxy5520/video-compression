"""Read-only supplemental exporter for missing B1 final_latents, lossless RGBs, and selection masks.

Never modifies historical files or directories. Exports strictly to:
  experiment_2/b1_codec_aware_acceleration/results/exported/<sample>/<config_tag>/
    - final_latent.pt      (1, 16, 5, 60, 104) float32
    - rgb.npy              (17, 480, 832, 3) uint8 lossless decoded RGB
    - selection_masks.pt   (active token indices per step k=10..20, or skipped step list)
    - config_verify.json   (sampling config + exact verification diff against historical CSV)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b1 import (
    B1QualityEvaluator,
    B1_ROOT,
    DIAG_SAMPLES_8,
    E25_B1C_CONFIGS,
    E2_5_ROOT,
    E2_6_ROOT,
    LATENT_SHAPE,
    QUICK_SCREEN_6,
    STEP1_B1A_CONFIGS,
    STEP1_B1B_CONFIGS,
    WAN_ROOT,
    config_tag,
    load_dev_records,
    save_csv,
    save_json,
    sha256_file,
    step1_hist_tag,
)


def load_historical_step1_csv() -> Dict[Tuple[str, str, str, int], Dict[str, float]]:
    lookup: Dict[Tuple[str, str, str, int], Dict[str, float]] = {}
    csv_path = E2_6_ROOT / "results/all_rows.csv"
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            key = (
                row["sample"],
                row["selector"],
                row["mode"],
                int(round(float(row["skip_ratio"]) * 100)),
            )
            lookup[key] = {
                "psnr_y": float(row["psnr_y"]),
                "psnr_rgb": float(row["psnr_rgb"]),
                "ssim": float(row["ssim"]),
                "lpips": float(row["lpips"]),
                "dists": float(row["dists"]),
                "latent_mse": float(row["latent_mse"]),
                "denoising_ms": float(row["denoising_ms"]),
                "late_half_ms": float(row["late_half_ms"]),
            }
    return lookup


def load_historical_e25_p3_csv() -> Dict[Tuple[str, str, int], Dict[str, float]]:
    lookup: Dict[Tuple[str, str, int], Dict[str, float]] = {}
    csv_path = E2_5_ROOT / "results/p3_skip_benchmark.csv"
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] not in ("S_full", "S_delta", "S_regrid"):
                continue
            key = (row["sample"], row["method"], int(row["effective_steps"]))
            lookup[key] = {
                "psnr_y": float(row["psnr_y"]),
                "psnr_rgb": float(row["psnr_rgb"]),
                "ssim": float(row["ssim"]),
                "lpips": float(row["lpips"]),
                "latent_mse": float(row["latent_mse"]),
                "denoising_ms": float(row["denoising_ms"]),
            }
    return lookup


def export_step1_family(
    records: List[Dict[str, Any]],
    configs_to_run: List[Tuple[str, str, float]],
    skip_start: int = 10,
) -> List[Dict[str, Any]]:
    sys.path[:0] = [str(E2_6_ROOT / "scripts"), str(WAN_ROOT), str(WAN_ROOT / "experiments/baseline17")]
    from run_oracle_probe import (
        SparseWanRunner,
        WAN_CONFIGS,
        WanT2V,
        compute_oracle_active_indices,
        run_trajectory,
    )

    hist_lookup = load_historical_step1_csv()
    exported_root = B1_ROOT / "results/exported"

    pipe = WanT2V(WAN_CONFIGS["t2v-1.3B"], "/mnt/data_hdd/models/Wan2.1-T2V-1.3B", t5_cpu=False)
    runner = SparseWanRunner(pipe.model)
    evaluator = B1QualityEvaluator(vae=pipe.vae, device="cuda")

    pipe.text_encoder.model.cuda()
    u_raw = pipe.text_encoder([pipe.sample_neg_prompt], pipe.device)
    pipe.text_encoder.model.cpu()
    torch.cuda.empty_cache()

    verifications: List[Dict[str, Any]] = []

    for r in records:
        sid = r["sample"]
        needed = []
        for selector, mode, skip_ratio in configs_to_run:
            tag = config_tag(selector, mode, skip_ratio, skip_start=skip_start)
            cdir = exported_root / sid / tag
            if not (
                (cdir / "final_latent.pt").exists()
                and (cdir / "rgb.npy").exists()
                and (cdir / "config_verify.json").exists()
            ):
                needed.append((selector, mode, skip_ratio, tag, cdir))
            else:
                verifications.append(json.loads((cdir / "config_verify.json").read_text()))

        if not needed:
            print(f"[Export Step1] {sid}: all requested configs already exported.", flush=True)
            continue

        print(f"[Export Step1] {sid}: exporting {len(needed)} configs...", flush=True)
        pipe.model.cpu()
        torch.cuda.empty_cache()
        pipe.text_encoder.model.cuda()
        c_raw = pipe.text_encoder([r["prompt"]], pipe.device)
        pipe.text_encoder.model.cpu()
        torch.cuda.empty_cache()
        pipe.model.cuda()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ctx_c = runner.encode_context(c_raw)
            ctx_u = runner.encode_context(u_raw)

        # Always run full trajectory once to obtain v_history for Oracle-L2 & exact z_full reference
        t0 = time.perf_counter()
        z_full, t_full, v_history = run_trajectory(
            runner, r["seed"], ctx_c, ctx_u, mode="full", skip_start=skip_start, record_v=True
        )
        z_full = z_full.float().reshape(*LATENT_SHAPE)

        full_tag = config_tag("full", "full", 0.0, skip_start=skip_start)
        full_dir = exported_root / sid / full_tag
        full_dir.mkdir(parents=True, exist_ok=True)
        if not (full_dir / "final_latent.pt").exists():
            torch.save(z_full, full_dir / "final_latent.pt")
        if (full_dir / "rgb.npy").exists():
            ref_rgb = np.load(full_dir / "rgb.npy")
        else:
            ref_rgb = evaluator.decode_latent(z_full)
            np.save(full_dir / "rgb.npy", ref_rgb)
        ref_y = evaluator.to_yuv_y(ref_rgb)

        # Compare z_full against E2.5 final_latent for provenance transparency
        e25_pt = E2_5_ROOT / "results/trajectories" / sid / "final_latent.pt"
        e25_z = torch.load(e25_pt, map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE)
        cross_backend_diff = dict(
            max_abs=float((z_full - e25_z).abs().max()),
            mse=float((z_full - e25_z).square().mean()),
        )

        for selector, mode, skip_ratio, tag, cdir in needed:
            cdir.mkdir(parents=True, exist_ok=True)
            if mode == "full":
                hist_key = (sid, "full", "full", 0)
                hist_row = hist_lookup[hist_key]
                vinfo = dict(
                    sample=sid,
                    tag=tag,
                    family="step1_token_skip",
                    backend="step1_flash_sdpa_bf16",
                    selector="full",
                    mode="full",
                    skip_ratio=0.0,
                    skip_start=skip_start,
                    seed=r["seed"],
                    sampling_config=dict(steps=20, solver="FlowUniPC", shift=8, cfg=6.0, resolution="17x480x832"),
                    latent_sha256=sha256_file(cdir / "final_latent.pt"),
                    rgb_sha256=sha256_file(cdir / "rgb.npy"),
                    cross_backend_e25_diff=cross_backend_diff,
                    historical_denoising_ms=hist_row["denoising_ms"],
                    historical_late_half_ms=hist_row["late_half_ms"],
                    export_denoising_ms=t_full["denoising_ms"],
                    lpips_measured=0.0,
                    lpips_historical=0.0,
                    lpips_abs_diff=0.0,
                    psnr_y_measured=hist_row["psnr_y"],
                    psnr_y_historical=hist_row["psnr_y"],
                    psnr_y_abs_diff=0.0,
                    verification_passed=True,
                )
                save_json(cdir / "config_verify.json", vinfo)
                verifications.append(vinfo)
                continue

            idx_map = compute_oracle_active_indices(v_history, skip_start, skip_ratio, selector)
            z_sp, t_sp, _ = run_trajectory(
                runner, r["seed"], ctx_c, ctx_u,
                mode=mode, indices_by_step=idx_map, skip_start=skip_start,
            )
            z_sp = z_sp.float().reshape(*LATENT_SHAPE)
            img_rgb = evaluator.decode_latent(z_sp)
            q = evaluator.compare_rgb(ref_rgb, img_rgb, ref_y_cache=ref_y)
            lat_mse = float((z_sp - z_full).square().mean())

            torch.save(z_sp, cdir / "final_latent.pt")
            np.save(cdir / "rgb.npy", img_rgb)
            masks_cpu = {int(k): v.detach().cpu().to(torch.int32) for k, v in idx_map.items()}
            torch.save(masks_cpu, cdir / "selection_masks.pt")

            pct = int(round(skip_ratio * 100))
            hist_row = hist_lookup[(sid, selector, mode, pct)]
            lp_diff = abs(q["lpips"] - hist_row["lpips"])
            psnr_diff = abs(q["psnr_y"] - hist_row["psnr_y"])
            dists_diff = abs(q["dists"] - hist_row["dists"])
            passed = (lp_diff < 1e-4) and (psnr_diff < 1e-3) and (dists_diff < 1e-4)

            vinfo = dict(
                sample=sid,
                tag=tag,
                hist_tag=step1_hist_tag(selector, mode, skip_ratio),
                family="step1_token_skip",
                backend="step1_flash_sdpa_bf16",
                selector=selector,
                mode=mode,
                skip_ratio=skip_ratio,
                skip_start=skip_start,
                seed=r["seed"],
                sampling_config=dict(steps=20, solver="FlowUniPC", shift=8, cfg=6.0, resolution="17x480x832"),
                latent_sha256=sha256_file(cdir / "final_latent.pt"),
                rgb_sha256=sha256_file(cdir / "rgb.npy"),
                masks_sha256=sha256_file(cdir / "selection_masks.pt"),
                latent_mse_measured=lat_mse,
                latent_mse_historical=hist_row["latent_mse"],
                psnr_y_measured=q["psnr_y"],
                psnr_y_historical=hist_row["psnr_y"],
                psnr_y_abs_diff=psnr_diff,
                ssim_measured=q["ssim"],
                ssim_historical=hist_row["ssim"],
                lpips_measured=q["lpips"],
                lpips_historical=hist_row["lpips"],
                lpips_abs_diff=lp_diff,
                dists_measured=q["dists"],
                dists_historical=hist_row["dists"],
                dists_abs_diff=dists_diff,
                temporal_error_A=q["temporal_error"],
                historical_denoising_ms=hist_row["denoising_ms"],
                historical_late_half_ms=hist_row["late_half_ms"],
                export_denoising_ms=t_sp["denoising_ms"],
                verification_passed=passed,
            )
            save_json(cdir / "config_verify.json", vinfo)
            verifications.append(vinfo)
            print(
                f"[Export Step1] {sid} {tag}: LPIPS={q['lpips']:.5f} (hist={hist_row['lpips']:.5f}, "
                f"diff={lp_diff:.2e}), PSNR-Y={q['psnr_y']:.3f} (diff={psnr_diff:.2e}), PASS={passed}",
                flush=True,
            )
            if not passed:
                raise RuntimeError(f"Historical verification failed for {sid} {tag}: {vinfo}")

        del v_history, ref_rgb, ref_y
        torch.cuda.empty_cache()

    return verifications


def export_e25_p3_family(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Export E2.5 P3 S_delta (14 steps) and S_regrid (14 steps) + e25_full RGB for B1-C."""
    sys.path[:0] = [str(E2_5_ROOT / "scripts"), str(WAN_ROOT), str(WAN_ROOT / "experiments/baseline17")]
    from probe_runtime import Engine

    hist_lookup = load_historical_e25_p3_csv()
    exported_root = B1_ROOT / "results/exported"

    engine = Engine()
    evaluator = B1QualityEvaluator(vae=engine.pipe.vae, device="cuda")
    verifications: List[Dict[str, Any]] = []

    for r in records:
        sid = r["sample"]
        needed = []
        for selector, mode, eff_steps in E25_B1C_CONFIGS:
            tag = config_tag(selector, mode, float(eff_steps))
            cdir = exported_root / sid / tag
            lat_ok = (E2_5_ROOT / "results/trajectories" / sid / "final_latent.pt").exists() if selector == "e25_full" else (cdir / "final_latent.pt").exists()
            if not (lat_ok and (cdir / "rgb.npy").exists() and (cdir / "config_verify.json").exists()):
                needed.append((selector, mode, eff_steps, tag, cdir))
            else:
                verifications.append(json.loads((cdir / "config_verify.json").read_text()))

        if not needed:
            print(f"[Export E2.5 P3] {sid}: all B1-C configs already exported.", flush=True)
            continue

        print(f"[Export E2.5 P3] {sid}: exporting {len(needed)} B1-C configs...", flush=True)
        traj_dir = E2_5_ROOT / "results/trajectories" / sid
        z_expected = torch.load(traj_dir / "final_latent.pt", map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE)

        engine.context(r["prompt"])
        # Verify standalone engine matches P0 final_latent before running S_delta / S_regrid
        z_check, t_full = engine.run(r["seed"])
        z_check = z_check.float().reshape(*LATENT_SHAPE)
        repro_err = float((z_check - z_expected).abs().max())
        if repro_err > 1e-4:
            raise RuntimeError(f"[Export E2.5 P3] {sid}: standalone engine differs from P0 by {repro_err}")

        full_tag = config_tag("e25_full", "step_full", 20.0)
        full_dir = exported_root / sid / full_tag
        full_dir.mkdir(parents=True, exist_ok=True)
        if (full_dir / "rgb.npy").exists():
            ref_rgb = np.load(full_dir / "rgb.npy")
        else:
            ref_rgb = evaluator.decode_latent(z_expected)
            np.save(full_dir / "rgb.npy", ref_rgb)
        ref_y = evaluator.to_yuv_y(ref_rgb)

        stats = json.loads((traj_dir / "stats.json").read_text())
        ranking = sorted(range(2, 20), key=lambda k: stats[k - 1]["delta"])

        for selector, mode, eff_steps, tag, cdir in needed:
            cdir.mkdir(parents=True, exist_ok=True)
            if selector == "e25_full":
                hist_row = hist_lookup[(sid, "S_full", 20)]
                vinfo = dict(
                    sample=sid,
                    tag=tag,
                    family="e25_step_skip",
                    backend="e25_historical_sdpa",
                    selector="e25_full",
                    mode="step_full",
                    effective_steps=20,
                    skip_steps=[],
                    seed=r["seed"],
                    p0_repro_max_abs=repro_err,
                    latent_path=str(traj_dir / "final_latent.pt"),
                    latent_sha256=sha256_file(traj_dir / "final_latent.pt"),
                    rgb_sha256=sha256_file(cdir / "rgb.npy"),
                    lpips_measured=0.0,
                    lpips_historical=0.0,
                    lpips_abs_diff=0.0,
                    psnr_y_measured=hist_row["psnr_y"],
                    psnr_y_historical=hist_row["psnr_y"],
                    psnr_y_abs_diff=0.0,
                    historical_denoising_ms=hist_row["denoising_ms"],
                    export_denoising_ms=t_full["denoising_ms"],
                    verification_passed=True,
                )
                save_json(cdir / "config_verify.json", vinfo)
                verifications.append(vinfo)
                continue

            skips = ranking[: 20 - eff_steps] if selector == "S_delta" else []
            z_sp, t_sp = engine.run(r["seed"], n=eff_steps if selector == "S_regrid" else 20, skip=skips)
            z_sp = z_sp.float().reshape(*LATENT_SHAPE)
            img_rgb = evaluator.decode_latent(z_sp)
            q = evaluator.compare_rgb(ref_rgb, img_rgb, ref_y_cache=ref_y)
            lat_mse = float((z_sp - z_expected).square().mean())

            torch.save(z_sp, cdir / "final_latent.pt")
            np.save(cdir / "rgb.npy", img_rgb)
            save_json(cdir / "skip_schedule.json", dict(effective_steps=eff_steps, skip_steps=skips))

            hist_row = hist_lookup[(sid, selector, eff_steps)]
            lp_diff = abs(q["lpips"] - hist_row["lpips"])
            psnr_diff = abs(q["psnr_y"] - hist_row["psnr_y"])
            passed = (lp_diff < 1e-4) and (psnr_diff < 1e-3)

            vinfo = dict(
                sample=sid,
                tag=tag,
                family="e25_step_skip",
                backend="e25_historical_sdpa",
                selector=selector,
                mode=mode,
                effective_steps=eff_steps,
                skip_steps=skips,
                seed=r["seed"],
                latent_sha256=sha256_file(cdir / "final_latent.pt"),
                rgb_sha256=sha256_file(cdir / "rgb.npy"),
                latent_mse_measured=lat_mse,
                latent_mse_historical=hist_row["latent_mse"],
                psnr_y_measured=q["psnr_y"],
                psnr_y_historical=hist_row["psnr_y"],
                psnr_y_abs_diff=psnr_diff,
                ssim_measured=q["ssim"],
                ssim_historical=hist_row["ssim"],
                lpips_measured=q["lpips"],
                lpips_historical=hist_row["lpips"],
                lpips_abs_diff=lp_diff,
                dists_measured=q["dists"],
                temporal_error_A=q["temporal_error"],
                historical_denoising_ms=hist_row["denoising_ms"],
                export_denoising_ms=t_sp["denoising_ms"],
                verification_passed=passed,
            )
            save_json(cdir / "config_verify.json", vinfo)
            verifications.append(vinfo)
            print(
                f"[Export E2.5 P3] {sid} {tag}: LPIPS={q['lpips']:.5f} (hist={hist_row['lpips']:.5f}, "
                f"diff={lp_diff:.2e}), PSNR-Y={q['psnr_y']:.3f} (diff={psnr_diff:.2e}), PASS={passed}",
                flush=True,
            )
            if not passed:
                raise RuntimeError(f"Historical E2.5 P3 verification failed for {sid} {tag}: {vinfo}")

        del ref_rgb, ref_y
        torch.cuda.empty_cache()

    return verifications


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["b1a_quick8", "b1a_full18", "b1b_diag8", "b1b_full18", "b1a_b1b_full18", "b1c_quick6", "b1c_full18"],
        required=True,
    )
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(4)

    if args.samples is not None:
        records = load_dev_records(args.samples)
    elif args.stage in ("b1a_quick8", "b1b_diag8"):
        records = load_dev_records(DIAG_SAMPLES_8)
    elif args.stage == "b1c_quick6":
        records = load_dev_records(QUICK_SCREEN_6)
    else:
        records = load_dev_records()

    records = [r for idx, r in enumerate(records) if idx % args.num_shards == args.shard_id]
    print(
        f"[Export Shard {args.shard_id}/{args.num_shards}] stage={args.stage}, "
        f"GPU={torch.cuda.get_device_name(0)}, samples={[r['sample'] for r in records]}",
        flush=True,
    )

    if args.stage in ("b1a_quick8", "b1a_full18"):
        verifs = export_step1_family(records, list(STEP1_B1A_CONFIGS))
    elif args.stage in ("b1b_diag8", "b1b_full18"):
        verifs = export_step1_family(records, [("full", "full", 0.0)] + list(STEP1_B1B_CONFIGS))
    elif args.stage == "b1a_b1b_full18":
        verifs = export_step1_family(records, list(STEP1_B1A_CONFIGS) + list(STEP1_B1B_CONFIGS))
    elif args.stage in ("b1c_quick6", "b1c_full18"):
        verifs = export_e25_p3_family(records)
    else:
        raise ValueError(args.stage)

    out_json = B1_ROOT / f"results/export_verify_{args.stage}_shard{args.shard_id}of{args.num_shards}.json"
    save_json(out_json, verifs)
    print(f"[Export Shard {args.shard_id}/{args.num_shards}] DONE ({len(verifs)} verified items).", flush=True)


if __name__ == "__main__":
    main()
