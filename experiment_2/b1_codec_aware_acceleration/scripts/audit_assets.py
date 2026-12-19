"""Gate 0: Audit reusable historical assets, verify SHA256/shapes, and run 3-point E2 Codec RD check.

Outputs under experiment_2/b1_codec_aware_acceleration/results/:
  - asset_manifest.json: complete per-sample, per-config, per-checkpoint asset & hash audit
  - missing_outputs.json: list of accelerated/reference final_latents & lossless RGBs to export
  - gate0_codec_rd_audit.csv & gate0_codec_rd_audit.json: 18-sample real bitstream + independent decode
    RD audit across I3_lambda16.pt, I3_lambda128.pt, I3_lambda1024.pt, marking dominated points.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b1 import (
    B1QualityEvaluator,
    B1_ROOT,
    E25_B1C_CONFIGS,
    E2_5_ROOT,
    E2_6_ROOT,
    EXP2_ROOT,
    LATENT_SHAPE,
    LVC1_CONTROL_CODECS,
    PRIMARY_E2_CODECS,
    PROJECT_ROOT,
    QUICK_SCREEN_6,
    STEP1_B1A_CONFIGS,
    STEP1_B1B_CONFIGS,
    WAN_ROOT,
    bytes_to_bpp,
    bytes_to_kbps,
    config_tag,
    find_pareto_frontier_min_distortion,
    load_dev_records,
    load_e2_codec_module,
    load_lvc1_module,
    save_csv,
    save_json,
    sha256_file,
)


def decode_batch_worker(batch_json: Path) -> None:
    """Independent subprocess decoder for real .lvc2 / .lvc1 bitstreams."""
    torch.set_num_threads(4)
    neural = load_e2_codec_module()
    lvc1 = load_lvc1_module()
    jobs = json.loads(batch_json.read_text())

    loaded_models: Dict[str, Any] = {}
    for j in jobs:
        if j["kind"] == "E2_I3":
            ckpt = j["checkpoint"]
            if ckpt not in loaded_models:
                loaded_models[ckpt] = (neural.load_model(ckpt).eval().requires_grad_(False), neural.sha(ckpt))
            model, model_id = loaded_models[ckpt]
            assert model_id == j["checkpoint_sha256"], "Checkpoint SHA256 mismatch in independent decoder!"
            slices = [neural.read_stream(s, model, model_id) for s in j["streams"]]
            assert len(slices) == 5, f"Expected 5 temporal slices, got {len(slices)}"
            rec = torch.cat(slices, dim=0).permute(1, 0, 2, 3)[None].float().numpy()
        elif j["kind"] == "LVC1":
            rec = lvc1.decode(j["stream"]).astype(np.float32)
        else:
            raise ValueError(f"Unknown codec kind: {j['kind']}")
        assert rec.shape == LATENT_SHAPE and np.isfinite(rec).all(), f"Invalid decoded shape/values: {rec.shape}"
        np.save(j["output"], rec)


def audit_files_and_build_manifest(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    exported_root = B1_ROOT / "results/exported"

    # 1. Checkpoints & codec modules
    codecs_info = []
    for name, ckpt_path in PRIMARY_E2_CODECS:
        exists = ckpt_path.exists()
        info: Dict[str, Any] = dict(
            codec_config=name,
            codec_family="E2_I3",
            path=str(ckpt_path),
            exists=exists,
        )
        if exists:
            c = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            info.update(
                bytes=ckpt_path.stat().st_size,
                sha256=sha256_file(ckpt_path),
                kind=c.get("kind"),
                channels=c.get("channels"),
            )
        codecs_info.append(info)

    lvc1_path = PROJECT_ROOT / "codec/lvc.py"
    for name, qcfg in LVC1_CONTROL_CODECS:
        codecs_info.append(
            dict(
                codec_config=name,
                codec_family="LVC1",
                path=str(lvc1_path),
                exists=lvc1_path.exists(),
                sha256=sha256_file(lvc1_path) if lvc1_path.exists() else None,
                quant_config=qcfg,
            )
        )

    # 2. Historical metric tables
    hist_tables = {}
    for label, rel in [
        ("step1_all_rows_csv", E2_6_ROOT / "results/all_rows.csv"),
        ("e25_p1_quality_csv", E2_5_ROOT / "results/p1_quality.csv"),
        ("e25_p1_trajectory_stats_csv", E2_5_ROOT / "results/p1_trajectory_stats.csv"),
        ("e25_p3_skip_benchmark_csv", E2_5_ROOT / "results/p3_skip_benchmark.csv"),
        ("dataset_manifest_json", EXP2_ROOT / "dataset_manifest.json"),
    ]:
        hist_tables[label] = dict(
            path=str(rel),
            exists=rel.exists(),
            bytes=rel.stat().st_size if rel.exists() else 0,
            sha256=sha256_file(rel) if rel.exists() else None,
        )

    # 3. Per-sample historical & B1-exported latent/RGB audit
    sample_assets = []
    missing_outputs = []

    all_step1_cfgs = STEP1_B1A_CONFIGS + STEP1_B1B_CONFIGS
    for r in records:
        sid = r["sample"]
        orig_pt = Path(r["path"])
        e25_pt = E2_5_ROOT / "results/trajectories" / sid / "final_latent.pt"

        item: Dict[str, Any] = dict(
            sample=sid,
            prompt_group=r["prompt_group"],
            seed=r["seed"],
            prompt=r["prompt"],
            historical_dataset_latent=dict(path=str(orig_pt), exists=orig_pt.exists()),
            e25_p0_final_latent=dict(path=str(e25_pt), exists=e25_pt.exists()),
            configs={},
        )
        if orig_pt.exists():
            t_orig = torch.load(orig_pt, map_location="cpu", weights_only=True)
            item["historical_dataset_latent"].update(
                shape=list(t_orig.shape),
                dtype=str(t_orig.dtype),
                sha256=sha256_file(orig_pt),
            )
        if e25_pt.exists():
            t_e25 = torch.load(e25_pt, map_location="cpu", weights_only=True)
            item["e25_p0_final_latent"].update(
                shape=list(t_e25.shape),
                dtype=str(t_e25.dtype),
                sha256=sha256_file(e25_pt),
            )

        # Check Step 1 configs (all 18 samples)
        for selector, mode, skip_ratio in all_step1_cfgs:
            tag = config_tag(selector, mode, skip_ratio, skip_start=10)
            cdir = exported_root / sid / tag
            lat_p = cdir / "final_latent.pt"
            rgb_p = cdir / "rgb.npy"
            avail = lat_p.exists() and rgb_p.exists()
            cinfo: Dict[str, Any] = dict(
                family="step1_token_skip",
                selector=selector,
                mode=mode,
                skip_ratio=skip_ratio,
                skip_start=10,
                latent_path=str(lat_p),
                rgb_path=str(rgb_p),
                available=avail,
            )
            if avail:
                zt = torch.load(lat_p, map_location="cpu", weights_only=True)
                rgb_arr = np.load(rgb_p, mmap_mode="r")
                cinfo.update(
                    latent_shape=list(zt.shape),
                    latent_dtype=str(zt.dtype),
                    latent_sha256=sha256_file(lat_p),
                    rgb_shape=list(rgb_arr.shape),
                    rgb_dtype=str(rgb_arr.dtype),
                    rgb_sha256=sha256_file(rgb_p),
                )
            else:
                stage = "B1-A" if (selector, mode, skip_ratio) in STEP1_B1A_CONFIGS else "B1-B"
                missing_outputs.append(
                    dict(sample=sid, tag=tag, stage=stage, family="step1_token_skip",
                         selector=selector, mode=mode, skip_ratio=skip_ratio)
                )
            item["configs"][tag] = cinfo

        # Check B1-C E2.5 P3 configs (required on QUICK_SCREEN_6)
        if sid in QUICK_SCREEN_6:
            for selector, mode, eff_steps in E25_B1C_CONFIGS:
                tag = config_tag(selector, mode, float(eff_steps))
                cdir = exported_root / sid / tag
                lat_p = e25_pt if selector == "e25_full" else (cdir / "final_latent.pt")
                rgb_p = cdir / "rgb.npy"
                avail = lat_p.exists() and rgb_p.exists()
                cinfo = dict(
                    family="e25_step_skip",
                    selector=selector,
                    mode=mode,
                    effective_steps=eff_steps,
                    latent_path=str(lat_p),
                    rgb_path=str(rgb_p),
                    available=avail,
                )
                if avail:
                    zt = torch.load(lat_p, map_location="cpu", weights_only=True)
                    rgb_arr = np.load(rgb_p, mmap_mode="r")
                    cinfo.update(
                        latent_shape=list(zt.shape),
                        latent_dtype=str(zt.dtype),
                        latent_sha256=sha256_file(lat_p),
                        rgb_shape=list(rgb_arr.shape),
                        rgb_dtype=str(rgb_arr.dtype),
                        rgb_sha256=sha256_file(rgb_p),
                    )
                else:
                    missing_outputs.append(
                        dict(sample=sid, tag=tag, stage="B1-C", family="e25_step_skip",
                             selector=selector, mode=mode, effective_steps=eff_steps)
                    )
                item["configs"][tag] = cinfo

        sample_assets.append(item)

    manifest = dict(
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        policy="historical_development 18 samples only; sealed test untouched; all historical directories read-only",
        backend_note=(
            "E2.5 P0/P3 used historical run_remote_baseline17.sdpa whereas E2.6 Step 1 SparseWanRunner used "
            "bf16 FlashAttention-2 fast_sdpa (sample_0000 max_abs diff = 0.5538, mse = 6.44e-4). "
            "B1 pairs every accelerated latent strictly with its same-backend full reference so A matches historical CSVs exactly."
        ),
        codecs=codecs_info,
        historical_tables=hist_tables,
        num_samples=len(sample_assets),
        num_missing_outputs=len(missing_outputs),
        samples=sample_assets,
    )
    save_json(B1_ROOT / "results/asset_manifest.json", manifest)
    save_json(B1_ROOT / "results/missing_outputs.json", missing_outputs)
    return manifest


def run_gate0_codec_rd_audit(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate I3_lambda16, I3_lambda128, I3_lambda1024 on all 18 full reference outputs."""
    sys.path[:0] = [str(WAN_ROOT)]
    from wan.configs import WAN_CONFIGS
    from wan.modules.vae import WanVAE

    print("[Gate 0] Loading frozen WanVAE and perceptual evaluators (LPIPS, DISTS, SSIM)...", flush=True)
    vae = WanVAE(
        vae_pth="/mnt/data_hdd/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth",
        device="cuda",
    )
    evaluator = B1QualityEvaluator(vae=vae, device="cuda")
    save_json(B1_ROOT / "results/quality_provenance.json", evaluator.provenance_dict())

    neural = load_e2_codec_module()
    e2_models = {}
    for cname, ckpt in PRIMARY_E2_CODECS:
        e2_models[cname] = (ckpt, neural.load_model(ckpt).eval().requires_grad_(False), neural.sha(ckpt))

    gate_root = B1_ROOT / "results/gate0_streams"
    rows: List[Dict[str, Any]] = []

    for r in records:
        sid = r["sample"]
        e25_pt = E2_5_ROOT / "results/trajectories" / sid / "final_latent.pt"
        z_full = torch.load(e25_pt, map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE)
        z_np = z_full.numpy()

        sdir = gate_root / sid
        sdir.mkdir(parents=True, exist_ok=True)
        jobs = []
        enc_stats = {}

        for cname, (ckpt, model, model_id) in e2_models.items():
            cdir = sdir / cname
            cdir.mkdir(parents=True, exist_ok=True)
            streams = []
            main_b, hyper_b, meta_b, total_b = 0, 0, 0, 0
            with torch.no_grad():
                for t, frame in enumerate(z_full[0].permute(1, 0, 2, 3)):
                    sp = cdir / f"slice_t{t}.lvc2"
                    st = neural.write_stream(sp, model, frame[None], model_id)
                    streams.append(str(sp))
                    total_b += sp.stat().st_size
                    main_b += st["main_bytes"]
                    hyper_b += st["hyper_bytes"]
                    meta_b += st["metadata_bytes"]
            assert total_b == main_b + hyper_b + meta_b
            rec_out = cdir / "decoded_latent.npy"
            jobs.append(
                dict(
                    kind="E2_I3",
                    codec_config=cname,
                    checkpoint=str(ckpt),
                    checkpoint_sha256=model_id,
                    streams=streams,
                    output=str(rec_out),
                )
            )
            enc_stats[cname] = dict(
                bytes=total_b,
                main_bytes=main_b,
                hyper_bytes=hyper_b,
                metadata_bytes=meta_b,
                checkpoint_sha256=model_id,
            )

        jobs_file = sdir / "decode_jobs.json"
        save_json(jobs_file, jobs)
        subprocess.run([sys.executable, __file__, "--decode-batch", str(jobs_file)], check=True)

        ref_rgb = evaluator.decode_latent(z_full)
        ref_y = evaluator.to_yuv_y(ref_rgb)

        sample_rows = []
        for cname, _ in PRIMARY_E2_CODECS:
            rec_np = np.load(sdir / cname / "decoded_latent.npy")
            u_rgb = evaluator.decode_latent(rec_np)
            q = evaluator.compare_rgb(ref_rgb, u_rgb, ref_y_cache=ref_y)
            st = enc_stats[cname]
            row = dict(
                sample=sid,
                prompt_group=r["prompt_group"],
                seed=r["seed"],
                codec_config=cname,
                checkpoint_sha256=st["checkpoint_sha256"],
                actual_bytes=st["bytes"],
                main_bytes=st["main_bytes"],
                hyper_bytes=st["hyper_bytes"],
                metadata_bytes=st["metadata_bytes"],
                bpp=bytes_to_bpp(st["bytes"]),
                kbps=bytes_to_kbps(st["bytes"]),
                latent_mse=float(np.mean((rec_np - z_np) ** 2)),
                psnr_y=q["psnr_y"],
                psnr_rgb=q["psnr_rgb"],
                ssim=q["ssim"],
                lpips=q["lpips"],
                dists=q["dists"],
                temporal_error=q["temporal_error"],
                independent_process_decode=True,
            )
            sample_rows.append(row)

        # Sort by actual_bytes and mark dominated points for LPIPS, DISTS, and PSNR-Y
        sample_rows.sort(key=lambda x: x["actual_bytes"])
        _, dom_lpips = find_pareto_frontier_min_distortion(
            [(x["actual_bytes"], x["lpips"], x["codec_config"]) for x in sample_rows]
        )
        _, dom_dists = find_pareto_frontier_min_distortion(
            [(x["actual_bytes"], x["dists"], x["codec_config"]) for x in sample_rows]
        )
        _, dom_psnry = find_pareto_frontier_min_distortion(
            [(x["actual_bytes"], -x["psnr_y"], x["codec_config"]) for x in sample_rows]
        )
        for rank_idx, x in enumerate(sample_rows):
            x["rate_rank"] = rank_idx + 1
            x["dominated_lpips"] = x["codec_config"] in set(dom_lpips)
            x["dominated_dists"] = x["codec_config"] in set(dom_dists)
            x["dominated_psnr_y"] = x["codec_config"] in set(dom_psnry)
            rows.append(x)

        print(
            f"[Gate 0] {sid}: "
            + " | ".join(
                f"{x['codec_config']}: {x['actual_bytes']}B, PSNR-Y={x['psnr_y']:.2f}, LPIPS={x['lpips']:.4f}"
                f"{' [DOM-LPIPS]' if x['dominated_lpips'] else ''}{' [DOM-PSNR]' if x['dominated_psnr_y'] else ''}"
                for x in sample_rows
            ),
            flush=True,
        )

    # Summarize Gate 0 Codec RD behavior across 18 videos
    by_codec = {}
    for cname, _ in PRIMARY_E2_CODECS:
        sub = [x for x in rows if x["codec_config"] == cname]
        by_codec[cname] = dict(
            n=len(sub),
            mean_bytes=float(np.mean([x["actual_bytes"] for x in sub])),
            mean_bpp=float(np.mean([x["bpp"] for x in sub])),
            mean_kbps=float(np.mean([x["kbps"] for x in sub])),
            mean_latent_mse=float(np.mean([x["latent_mse"] for x in sub])),
            mean_psnr_y=float(np.mean([x["psnr_y"] for x in sub])),
            mean_ssim=float(np.mean([x["ssim"] for x in sub])),
            mean_lpips=float(np.mean([x["lpips"] for x in sub])),
            mean_dists=float(np.mean([x["dists"] for x in sub])),
            dominated_lpips_count=int(sum(1 for x in sub if x["dominated_lpips"])),
            dominated_dists_count=int(sum(1 for x in sub if x["dominated_dists"])),
            dominated_psnr_y_count=int(sum(1 for x in sub if x["dominated_psnr_y"])),
        )

    samples_strictly_monotonic_lpips = 0
    samples_strictly_monotonic_psnry = 0
    for r in records:
        sub = sorted([x for x in rows if x["sample"] == r["sample"]], key=lambda x: x["actual_bytes"])
        if all(not x["dominated_lpips"] for x in sub):
            samples_strictly_monotonic_lpips += 1
        if all(not x["dominated_psnr_y"] for x in sub):
            samples_strictly_monotonic_psnry += 1

    summary = dict(
        num_samples=len(records),
        total_codec_evaluations=len(rows),
        by_codec=by_codec,
        samples_with_all_3_non_dominated_lpips=samples_strictly_monotonic_lpips,
        samples_with_all_3_non_dominated_psnr_y=samples_strictly_monotonic_psnry,
        lvc1_control_recommended=(samples_strictly_monotonic_lpips < 15 or samples_strictly_monotonic_psnry < 15),
        rows=rows,
    )
    save_json(B1_ROOT / "results/gate0_codec_rd_audit.json", summary)
    save_csv(B1_ROOT / "results/gate0_codec_rd_audit.csv", rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decode-batch", type=str, default=None)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()

    if args.decode_batch:
        decode_batch_worker(Path(args.decode_batch))
        return

    records = load_dev_records()
    manifest = audit_files_and_build_manifest(records)
    print(
        f"[Audit] Built asset_manifest.json: {manifest['num_samples']} samples, "
        f"{manifest['num_missing_outputs']} missing B1 outputs.",
        flush=True,
    )
    if args.manifest_only:
        return

    summary = run_gate0_codec_rd_audit(records)
    print(
        f"[Gate 0 Done] Non-dominated 3-point samples: "
        f"LPIPS={summary['samples_with_all_3_non_dominated_lpips']}/18, "
        f"PSNR-Y={summary['samples_with_all_3_non_dominated_psnr_y']}/18, "
        f"LVC1 mechanism control recommended={summary['lvc1_control_recommended']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
