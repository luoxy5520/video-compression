"""Evaluate four-corner Codec × DiT acceleration metrics (A, C, M, T, rho, Delta) and matched-rate Delta.

Strictly enforces:
  1. Same-backend full reference pairing (Step 1 sparse configs -> step1_full; E2.5 P3 -> e25_full).
  2. Real on-disk bitstreams (.lvc2 / .lvc1) with every temporal slice decoded by a fresh subprocess.
  3. Caching of uncompressed A and full-reference Codec baseline C across all accelerated configs.
  4. Per-sample log(Bytes) matched-rate interpolation strictly between adjacent non-dominated points (no extrapolation).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b1 import (
    B1QualityEvaluator,
    B1_ROOT,
    DIAG_SAMPLES_8,
    E25_B1C_CONFIGS,
    E2_5_ROOT,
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
    interpolate_matched_rate_distortion,
    load_dev_records,
    load_e2_codec_module,
    load_lvc1_module,
    save_csv,
    save_json,
    sha256_file,
)

MAIN_TABLE_COLUMNS = [
    "sample",
    "prompt_group",
    "seed",
    "selector",
    "mode",
    "skip_ratio",
    "skip_start",
    "checkpoint_sha256",
    "codec_config",
    "A",
    "C",
    "M",
    "T",
    "rho",
    "Delta",
    "bytes_full",
    "bytes_accel",
    "bpp_full",
    "bpp_accel",
    "matched_rate_delta",
    "matched_rate_valid",
    "temporal_error",
    "provenance",
    # Extended diagnostic & cross-check metrics (Section 4.2 & 4.3)
    "codec_family",
    "stage",
    "kbps_full",
    "kbps_accel",
    "byte_ratio_accel_over_full",
    "A_dists",
    "C_dists",
    "M_dists",
    "T_dists",
    "rho_dists",
    "Delta_dists",
    "A_psnr_y",
    "C_psnr_y",
    "M_psnr_y",
    "T_psnr_y",
    "Delta_psnr_y",
    "A_ssim",
    "C_ssim",
    "M_ssim",
    "T_ssim",
    "Delta_ssim",
    "temporal_error_A",
    "temporal_error_C",
    "temporal_error_M",
    "temporal_delta",
    "matched_rate_C",
    "matched_rate_bracket",
    "matched_rate_delta_dists",
    "matched_rate_delta_temporal",
    "latent_mse_A",
    "latent_mse_C",
    "latent_mse_M",
    "latent_mse_T",
    "latent_mse_accel_self",
    "main_bytes_full",
    "hyper_bytes_full",
    "metadata_bytes_full",
    "main_bytes_accel",
    "hyper_bytes_accel",
    "metadata_bytes_accel",
    "encode_ms_accel",
    "decode_ms_accel",
    "vae_ms_accel",
]


def decode_worker(batch_json: Path) -> None:
    """Fresh independent subprocess decoding real bitstreams from disk."""
    torch.set_num_threads(4)
    neural = load_e2_codec_module()
    lvc1 = load_lvc1_module()
    jobs = json.loads(batch_json.read_text())
    loaded: Dict[str, Any] = {}
    timings: Dict[str, float] = {}

    for j in jobs:
        t0 = time.perf_counter()
        if j["codec_family"] == "E2_I3":
            ckpt = j["checkpoint"]
            if ckpt not in loaded:
                loaded[ckpt] = (neural.load_model(ckpt).eval().requires_grad_(False), neural.sha(ckpt))
            model, model_id = loaded[ckpt]
            assert model_id == j["checkpoint_sha256"], "Checkpoint SHA256 mismatch in independent decoder"
            slices = [neural.read_stream(s, model, model_id) for s in j["streams"]]
            assert len(slices) == 5
            rec = torch.cat(slices, dim=0).permute(1, 0, 2, 3)[None].float().numpy()
        elif j["codec_family"] == "LVC1":
            rec = lvc1.decode(j["stream"]).astype(np.float32)
        else:
            raise ValueError(f"Unknown codec_family: {j['codec_family']}")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert rec.shape == LATENT_SHAPE and np.isfinite(rec).all()
        np.save(j["output"], rec)
        timings[j["job_id"]] = dt_ms

    save_json(batch_json.with_suffix(".timings.json"), timings)


def load_exported_latent_and_rgb(sample: str, tag: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    exported_root = B1_ROOT / "results/exported" / sample / tag
    verify = json.loads((exported_root / "config_verify.json").read_text())
    if tag == "e25_full":
        lat_path = E2_5_ROOT / "results/trajectories" / sample / "final_latent.pt"
    else:
        lat_path = exported_root / "final_latent.pt"
    z = torch.load(lat_path, map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE).numpy()
    rgb = np.load(exported_root / "rgb.npy")
    return z, rgb, verify


def batch_prepare_sample_codecs(
    sample: str,
    tag_to_z: Dict[str, np.ndarray],
    codec_specs: Sequence[Tuple[str, str, Any]],
    evaluator: B1QualityEvaluator,
    neural_mod: Any,
    lvc1_mod: Any,
    e2_models_cache: Dict[str, Tuple[Path, Any, str]],
    lvc1_sha: str,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Encode all uncached (tag, codec) streams for one sample, decode all in a fresh independent subprocess,
    and run frozen Wan VAE to produce u_rgb.npy.
    """
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pending_items: List[Dict[str, Any]] = []
    decode_jobs: List[Dict[str, Any]] = []

    for tag, z_np in tag_to_z.items():
        for codec_family, codec_name, codec_param in codec_specs:
            cdir = B1_ROOT / "results/codec_cache" / sample / f"{tag}__{codec_name}"
            meta_path = cdir / "codec_out.json"
            rec_path = cdir / "rec_latent.npy"
            rgb_path = cdir / "u_rgb.npy"

            if meta_path.exists() and rec_path.exists() and rgb_path.exists():
                results[(tag, codec_name)] = json.loads(meta_path.read_text())
                continue

            cdir.mkdir(parents=True, exist_ok=True)
            t_enc0 = time.perf_counter()
            job_id = f"{sample}__{tag}__{codec_name}"

            if codec_family == "E2_I3":
                ckpt_path, model, model_id = e2_models_cache[codec_name]
                streams = []
                total_b, main_b, hyper_b, meta_b = 0, 0, 0, 0
                z_t = torch.from_numpy(z_np)
                with torch.no_grad():
                    for t_idx, frame in enumerate(z_t[0].permute(1, 0, 2, 3)):
                        sp = cdir / f"slice_t{t_idx}.lvc2"
                        st = neural_mod.write_stream(sp, model, frame[None], model_id)
                        streams.append(str(sp))
                        total_b += sp.stat().st_size
                        main_b += st["main_bytes"]
                        hyper_b += st["hyper_bytes"]
                        meta_b += st["metadata_bytes"]
                encode_ms = (time.perf_counter() - t_enc0) * 1000.0
                assert total_b == main_b + hyper_b + meta_b
                decode_jobs.append(
                    dict(
                        job_id=job_id,
                        codec_family="E2_I3",
                        codec_config=codec_name,
                        checkpoint=str(ckpt_path),
                        checkpoint_sha256=model_id,
                        streams=streams,
                        output=str(rec_path),
                    )
                )
                ckpt_sha = model_id
            elif codec_family == "LVC1":
                sp = cdir / f"{codec_name}.lvc1"
                st = lvc1_mod.encode(
                    z_np,
                    sp,
                    codec_param,
                    dict(algorithm="zstd"),
                    dict(frames=17, fps=16),
                )
                encode_ms = (time.perf_counter() - t_enc0) * 1000.0
                total_b = sp.stat().st_size
                assert total_b == st["total_bytes"]
                main_b = st["payload_bytes"]
                hyper_b = 0
                meta_b = st["header_bytes"]
                decode_jobs.append(
                    dict(
                        job_id=job_id,
                        codec_family="LVC1",
                        codec_config=codec_name,
                        checkpoint_sha256=lvc1_sha,
                        stream=str(sp),
                        output=str(rec_path),
                    )
                )
                ckpt_sha = lvc1_sha
            else:
                raise ValueError(codec_family)

            pending_items.append(
                dict(
                    job_id=job_id,
                    tag=tag,
                    z_np=z_np,
                    codec_family=codec_family,
                    codec_name=codec_name,
                    ckpt_sha=ckpt_sha,
                    total_b=int(total_b),
                    main_b=int(main_b),
                    hyper_b=int(hyper_b),
                    meta_b=int(meta_b),
                    encode_ms=encode_ms,
                    meta_path=meta_path,
                    rec_path=rec_path,
                    rgb_path=rgb_path,
                )
            )

    if decode_jobs:
        sample_cache_dir = B1_ROOT / "results/codec_cache" / sample
        sample_cache_dir.mkdir(parents=True, exist_ok=True)
        jobs_json = sample_cache_dir / "batch_decode_jobs.json"
        save_json(jobs_json, decode_jobs)
        subprocess.run([sys.executable, __file__, "--decode-worker", str(jobs_json)], check=True)
        timings = json.loads(jobs_json.with_suffix(".timings.json").read_text())

        for item in pending_items:
            rec_np = np.load(item["rec_path"])
            z_np = item["z_np"]
            torch.cuda.synchronize()
            t_vae0 = time.perf_counter()
            u_rgb = evaluator.decode_latent(rec_np)
            torch.cuda.synchronize()
            vae_ms = (time.perf_counter() - t_vae0) * 1000.0
            np.save(item["rgb_path"], u_rgb)

            per_ch_mse = [float(np.mean((rec_np[0, c] - z_np[0, c]) ** 2)) for c in range(16)]
            per_ch_max_abs = [float(np.max(np.abs(z_np[0, c]))) for c in range(16)]
            info = dict(
                sample=sample,
                tag=item["tag"],
                codec_family=item["codec_family"],
                codec_config=item["codec_name"],
                checkpoint_sha256=item["ckpt_sha"],
                bytes=item["total_b"],
                main_bytes=item["main_b"],
                hyper_bytes=item["hyper_b"],
                metadata_bytes=item["meta_b"],
                bpp=bytes_to_bpp(item["total_b"]),
                kbps=bytes_to_kbps(item["total_b"]),
                self_latent_mse=float(np.mean((rec_np - z_np) ** 2)),
                per_channel_self_mse=per_ch_mse,
                per_channel_input_max_abs=per_ch_max_abs,
                encode_ms=item["encode_ms"],
                decode_ms=float(timings[item["job_id"]]),
                vae_ms=vae_ms,
                independent_process_decode=True,
                rec_latent_path=str(item["rec_path"]),
                u_rgb_path=str(item["rgb_path"]),
            )
            save_json(item["meta_path"], info)
            results[(item["tag"], item["codec_name"])] = info

    return results


def build_task_specs(stage: str) -> List[Tuple[str, str, str, float, int, str, List[str]]]:
    """Return list of (stage_label, full_tag, selector, mode, skip_ratio, skip_start, provenance_tag, default_samples)."""
    specs = []
    all_18 = [r["sample"] for r in load_dev_records()]
    if stage in ("b1a", "b1a_quick8", "all"):
        s_list = DIAG_SAMPLES_8 if stage == "b1a_quick8" else all_18
        for selector, mode, sr in STEP1_B1A_CONFIGS:
            if mode == "full":
                continue
            specs.append(("B1-A", "step1_full", selector, mode, sr, 10, "step1_token_skip_bf16_fa2", s_list))
    if stage in ("b1b_diag8", "b1b_full18", "all"):
        s_list = DIAG_SAMPLES_8 if stage == "b1b_diag8" else all_18
        for selector, mode, sr in STEP1_B1B_CONFIGS:
            specs.append(("B1-B", "step1_full", selector, mode, sr, 10, "step1_token_skip_bf16_fa2", s_list))
    if stage in ("b1c_quick6", "b1c_full18", "all"):
        s_list = QUICK_SCREEN_6 if stage in ("b1c_quick6", "all") else all_18
        for selector, mode, eff_steps in E25_B1C_CONFIGS:
            if selector == "e25_full":
                continue
            specs.append(("B1-C", "e25_full", selector, mode, float(eff_steps), 0, "e25_p3_step_skip_hist_sdpa", s_list))
    return specs


def evaluate_pairs(
    stage: str,
    include_lvc1_control: bool,
    samples_override: Optional[Sequence[str]],
    shard_id: int,
    num_shards: int,
) -> None:
    sys.path[:0] = [str(WAN_ROOT)]
    from wan.modules.vae import WanVAE

    all_records = {r["sample"]: r for r in load_dev_records()}
    task_specs = build_task_specs(stage)

    codec_specs: List[Tuple[str, str, Any]] = [
        ("E2_I3", cname, ckpt) for cname, ckpt in PRIMARY_E2_CODECS
    ]
    if include_lvc1_control:
        codec_specs.extend([("LVC1", cname, qcfg) for cname, qcfg in LVC1_CONTROL_CODECS])

    # Determine unique samples needed in this shard
    sample_set = sorted(
        set(samples_override)
        if samples_override is not None
        else {s for spec in task_specs for s in spec[7]}
    )
    shard_samples = [s for idx, s in enumerate(sample_set) if idx % num_shards == shard_id]
    print(
        f"[Eval Shard {shard_id}/{num_shards}] stage={stage}, lvc1={include_lvc1_control}, "
        f"samples={shard_samples}",
        flush=True,
    )

    vae = WanVAE(
        vae_pth="/mnt/data_hdd/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth",
        device="cuda",
    )
    evaluator = B1QualityEvaluator(vae=vae, device="cuda")
    neural_mod = load_e2_codec_module()
    lvc1_mod = load_lvc1_module()
    lvc1_sha = sha256_file(PROJECT_ROOT / "codec/lvc.py")

    e2_models_cache = {}
    for cname, ckpt in PRIMARY_E2_CODECS:
        e2_models_cache[cname] = (ckpt, neural_mod.load_model(ckpt).eval().requires_grad_(False), neural_mod.sha(ckpt))

    for sid in shard_samples:
        rec = all_records[sid]
        # Group task_specs applicable to this sample
        sid_specs = [
            sp for sp in task_specs
            if (sid in sp[7] or (samples_override is not None and sid in samples_override))
        ]
        if not sid_specs:
            continue

        # Load all needed full & accelerated latents/RGBs for this sample
        full_tags_needed = sorted({sp[1] for sp in sid_specs})
        tag_to_z: Dict[str, np.ndarray] = {}
        tag_to_rgb: Dict[str, np.ndarray] = {}
        full_data: Dict[str, Dict[str, Any]] = {}

        for ftag in full_tags_needed:
            z_f, v_rgb, f_verify = load_exported_latent_and_rgb(sid, ftag)
            v_y = evaluator.to_yuv_y(v_rgb)
            full_data[ftag] = dict(z=z_f, rgb=v_rgb, y=v_y, verify=f_verify)
            tag_to_z[ftag] = z_f
            tag_to_rgb[ftag] = v_rgb

        valid_sid_specs = []
        for sp in sid_specs:
            _, _, selector, mode, sr, skip_start, _, _ = sp
            atag = config_tag(selector, mode, sr, skip_start=skip_start)
            exp_dir = B1_ROOT / "results/exported" / sid / atag
            if not (exp_dir / "config_verify.json").exists():
                print(f"[Eval Skip] {sid} {atag} not exported yet, skipping.", flush=True)
                continue
            if atag not in tag_to_z:
                z_a, va_rgb, _ = load_exported_latent_and_rgb(sid, atag)
                tag_to_z[atag] = z_a
                tag_to_rgb[atag] = va_rgb
            valid_sid_specs.append((sp, atag))

        # Batch-encode all uncached streams for this sample & decode all in ONE fresh subprocess
        sample_codec_outs = batch_prepare_sample_codecs(
            sid, tag_to_z, codec_specs, evaluator, neural_mod, lvc1_mod, e2_models_cache, lvc1_sha
        )

        full_codec_metrics: Dict[Tuple[str, str], Dict[str, Any]] = {}
        full_uc_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for ftag in full_tags_needed:
            v_rgb = full_data[ftag]["rgb"]
            v_y = full_data[ftag]["y"]
            for cspec in codec_specs:
                cfam, cname, _ = cspec
                c_out = sample_codec_outs[(ftag, cname)]
                u_c_rgb = np.load(c_out["u_rgb_path"])
                u_c_y = evaluator.to_yuv_y(u_c_rgb)
                rec_c_z = np.load(c_out["rec_latent_path"])
                full_uc_cache[(ftag, cname)] = (u_c_rgb, u_c_y, rec_c_z)

                c_eval_path = B1_ROOT / "results/codec_cache" / sid / f"{ftag}__{cname}" / "baseline_C_metrics.json"
                if c_eval_path.exists():
                    c_q = json.loads(c_eval_path.read_text())
                else:
                    c_q = evaluator.compare_rgb(v_rgb, u_c_rgb, ref_y_cache=v_y, img_y_cache=u_c_y)
                    c_q["codec_info"] = c_out
                    c_q["sample"] = sid
                    c_q["prompt_group"] = rec["prompt_group"]
                    c_q["seed"] = rec["seed"]
                    c_q["full_tag"] = ftag
                    save_json(c_eval_path, c_q)
                full_codec_metrics[(ftag, cname)] = c_q

        # Evaluate each accelerated configuration on this sample
        for (stage_lbl, ftag, selector, mode, sr, skip_start, prov_base, _), atag in valid_sid_specs:
            z_a, va_rgb = tag_to_z[atag], tag_to_rgb[atag]
            fdata = full_data[ftag]
            z_f, v_rgb, v_y = fdata["z"], fdata["rgb"], fdata["y"]

            # 1. Uncompressed A (computed once per (sample, atag) and cached)
            a_cache_path = B1_ROOT / "results/pair_cache" / sid / f"A__{atag}__vs__{ftag}.json"
            if a_cache_path.exists():
                a_q = json.loads(a_cache_path.read_text())
            else:
                a_q = evaluator.compare_rgb(v_rgb, va_rgb, ref_y_cache=v_y)
                a_q["latent_mse_A"] = float(np.mean((z_a - z_f) ** 2))
                save_json(a_cache_path, a_q)

            # 2. Each Codec operating point
            for cspec in codec_specs:
                cfam, cname, _ = cspec
                pair_out_path = B1_ROOT / "results/pair_cache" / sid / f"PAIR__{atag}__{cname}.json"
                if pair_out_path.exists():
                    continue

                ac_out = sample_codec_outs[(atag, cname)]
                c_q = full_codec_metrics[(ftag, cname)]
                c_out = c_q["codec_info"]

                u_c_rgb, u_c_y, rec_c_z = full_uc_cache[(ftag, cname)]
                u_ac_rgb = np.load(ac_out["u_rgb_path"])
                rec_ac_z = np.load(ac_out["rec_latent_path"])
                u_ac_y = evaluator.to_yuv_y(u_ac_rgb)

                m_q = evaluator.compare_rgb(u_c_rgb, u_ac_rgb, ref_y_cache=u_c_y, img_y_cache=u_ac_y)
                t_q = evaluator.compare_rgb(v_rgb, u_ac_rgb, ref_y_cache=v_y, img_y_cache=u_ac_y)

                A_val = float(a_q["lpips"])
                C_val = float(c_q["lpips"])
                M_val = float(m_q["lpips"])
                T_val = float(t_q["lpips"])
                rho_val = float(M_val / A_val) if A_val > 1e-6 else None
                delta_val = float(T_val - C_val)

                A_dists = float(a_q["dists"])
                C_dists = float(c_q["dists"])
                M_dists = float(m_q["dists"])
                T_dists = float(t_q["dists"])
                rho_dists = float(M_dists / A_dists) if A_dists > 1e-6 else None
                delta_dists = float(T_dists - C_dists)

                # Normalize skip_ratio reporting: for B1-C 14 effective steps -> 0.30 step skip (6/20)
                reported_skip_ratio = float((20.0 - sr) / 20.0) if sr > 1.0 else float(sr)

                pair_record = dict(
                    sample=sid,
                    prompt_group=rec["prompt_group"],
                    seed=rec["seed"],
                    stage=stage_lbl,
                    full_tag=ftag,
                    accel_tag=atag,
                    selector=selector,
                    mode=mode,
                    skip_ratio=reported_skip_ratio,
                    skip_start=skip_start,
                    codec_family=cfam,
                    codec_config=cname,
                    checkpoint_sha256=ac_out["checkpoint_sha256"],
                    A=A_val,
                    C=C_val,
                    M=M_val,
                    T=T_val,
                    rho=rho_val,
                    Delta=delta_val,
                    bytes_full=c_out["bytes"],
                    bytes_accel=ac_out["bytes"],
                    bpp_full=c_out["bpp"],
                    bpp_accel=ac_out["bpp"],
                    kbps_full=c_out["kbps"],
                    kbps_accel=ac_out["kbps"],
                    byte_ratio_accel_over_full=float(ac_out["bytes"] / c_out["bytes"]),
                    temporal_error=float(t_q["temporal_error"]),
                    temporal_error_A=float(a_q["temporal_error"]),
                    temporal_error_C=float(c_q["temporal_error"]),
                    temporal_error_M=float(m_q["temporal_error"]),
                    temporal_delta=float(t_q["temporal_error"] - c_q["temporal_error"]),
                    provenance=(
                        f"{prov_base}|ref={ftag}|codec={cfam}:{cname}|independent_decode=True|"
                        f"lpips_alex_v0.1|17x832x480"
                    ),
                    A_dists=A_dists,
                    C_dists=C_dists,
                    M_dists=M_dists,
                    T_dists=T_dists,
                    rho_dists=rho_dists,
                    Delta_dists=delta_dists,
                    A_psnr_y=float(a_q["psnr_y"]),
                    C_psnr_y=float(c_q["psnr_y"]),
                    M_psnr_y=float(m_q["psnr_y"]),
                    T_psnr_y=float(t_q["psnr_y"]),
                    Delta_psnr_y=float(t_q["psnr_y"] - c_q["psnr_y"]),
                    A_ssim=float(a_q["ssim"]),
                    C_ssim=float(c_q["ssim"]),
                    M_ssim=float(m_q["ssim"]),
                    T_ssim=float(t_q["ssim"]),
                    Delta_ssim=float(t_q["ssim"] - c_q["ssim"]),
                    latent_mse_A=float(a_q["latent_mse_A"]),
                    latent_mse_C=float(c_out["self_latent_mse"]),
                    latent_mse_M=float(np.mean((rec_ac_z - rec_c_z) ** 2)),
                    latent_mse_T=float(np.mean((rec_ac_z - z_f) ** 2)),
                    latent_mse_accel_self=float(ac_out["self_latent_mse"]),
                    main_bytes_full=c_out["main_bytes"],
                    hyper_bytes_full=c_out["hyper_bytes"],
                    metadata_bytes_full=c_out["metadata_bytes"],
                    main_bytes_accel=ac_out["main_bytes"],
                    hyper_bytes_accel=ac_out["hyper_bytes"],
                    metadata_bytes_accel=ac_out["metadata_bytes"],
                    encode_ms_accel=ac_out["encode_ms"],
                    decode_ms_accel=ac_out["decode_ms"],
                    vae_ms_accel=ac_out["vae_ms"],
                    per_frame=dict(
                        A_lpips=a_q["lpips_frames"],
                        C_lpips=c_q["lpips_frames"],
                        M_lpips=m_q["lpips_frames"],
                        T_lpips=t_q["lpips_frames"],
                        A_dists=a_q["dists_frames"],
                        C_dists=c_q["dists_frames"],
                        M_dists=m_q["dists_frames"],
                        T_dists=t_q["dists_frames"],
                    ),
                )
                save_json(pair_out_path, pair_record)
                rho_str = f"{rho_val:.3f}" if rho_val is not None else "NA"
                print(
                    f"[Pair] {sid} | {atag} | {cname}: "
                    f"A={A_val:.4f}, C={C_val:.4f}, M={M_val:.4f}, T={T_val:.4f}, "
                    f"rho={rho_str}, Delta={delta_val:+.4f}, Bytes={ac_out['bytes']}/{c_out['bytes']}",
                    flush=True,
                )


def aggregate_and_compute_matched_rate() -> None:
    """Aggregate all cached baseline C and pair evaluations, compute matched-rate Delta, and write master CSVs."""
    baseline_files = sorted((B1_ROOT / "results/codec_cache").glob("*/*/baseline_C_metrics.json"))
    baselines: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    baseline_rows: List[Dict[str, Any]] = []

    for bf in baseline_files:
        b = json.loads(bf.read_text())
        ci = b["codec_info"]
        key = (b["sample"], b["full_tag"], ci["codec_family"])
        entry = dict(
            sample=b["sample"],
            prompt_group=b["prompt_group"],
            seed=b["seed"],
            full_tag=b["full_tag"],
            codec_family=ci["codec_family"],
            codec_config=ci["codec_config"],
            checkpoint_sha256=ci["checkpoint_sha256"],
            bytes_full=ci["bytes"],
            bpp_full=ci["bpp"],
            kbps_full=ci["kbps"],
            main_bytes_full=ci["main_bytes"],
            hyper_bytes_full=ci["hyper_bytes"],
            metadata_bytes_full=ci["metadata_bytes"],
            C=float(b["lpips"]),
            C_dists=float(b["dists"]),
            C_psnr_y=float(b["psnr_y"]),
            C_ssim=float(b["ssim"]),
            temporal_error_C=float(b["temporal_error"]),
            latent_mse_C=float(ci["self_latent_mse"]),
            encode_ms_full=float(ci["encode_ms"]),
            decode_ms_full=float(ci["decode_ms"]),
            vae_ms_full=float(ci["vae_ms"]),
        )
        baselines.setdefault(key, []).append(entry)
        baseline_rows.append(entry)

    # Mark dominated baseline points within each (sample, full_tag, codec_family)
    frontiers_lpips: Dict[Tuple[str, str, str], List[Tuple[float, float, str]]] = {}
    frontiers_dists: Dict[Tuple[str, str, str], List[Tuple[float, float, str]]] = {}
    frontiers_temp: Dict[Tuple[str, str, str], List[Tuple[float, float, str]]] = {}

    for key, entries in baselines.items():
        fr_lp, dom_lp = find_pareto_frontier_min_distortion(
            [(e["bytes_full"], e["C"], e["codec_config"]) for e in entries]
        )
        fr_ds, dom_ds = find_pareto_frontier_min_distortion(
            [(e["bytes_full"], e["C_dists"], e["codec_config"]) for e in entries]
        )
        fr_tm, dom_tm = find_pareto_frontier_min_distortion(
            [(e["bytes_full"], e["temporal_error_C"], e["codec_config"]) for e in entries]
        )
        frontiers_lpips[key] = fr_lp
        frontiers_dists[key] = fr_ds
        frontiers_temp[key] = fr_tm
        for e in entries:
            e["dominated_lpips"] = e["codec_config"] in set(dom_lp)
            e["dominated_dists"] = e["codec_config"] in set(dom_ds)

    baseline_rows.sort(key=lambda x: (x["codec_family"], x["full_tag"], x["sample"], x["bytes_full"]))
    save_csv(B1_ROOT / "results/b1_codec_only_baselines.csv", baseline_rows)

    pair_files = sorted((B1_ROOT / "results/pair_cache").glob("*/PAIR__*.json"))
    all_rows: List[Dict[str, Any]] = []
    per_frame_store: Dict[str, Any] = {}

    for pf in pair_files:
        p = json.loads(pf.read_text())
        key = (p["sample"], p["full_tag"], p["codec_family"])

        c_hat, valid_lp, bracket_lp = interpolate_matched_rate_distortion(
            frontiers_lpips.get(key, []), float(p["bytes_accel"])
        )
        ds_hat, valid_ds, _ = interpolate_matched_rate_distortion(
            frontiers_dists.get(key, []), float(p["bytes_accel"])
        )
        tm_hat, valid_tm, _ = interpolate_matched_rate_distortion(
            frontiers_temp.get(key, []), float(p["bytes_accel"])
        )

        p["matched_rate_valid"] = bool(valid_lp)
        p["matched_rate_C"] = c_hat
        p["matched_rate_delta"] = float(p["T"] - c_hat) if (valid_lp and c_hat is not None) else None
        p["matched_rate_bracket"] = bracket_lp
        p["matched_rate_delta_dists"] = float(p["T_dists"] - ds_hat) if (valid_ds and ds_hat is not None) else None
        p["matched_rate_delta_temporal"] = float(p["temporal_error"] - tm_hat) if (valid_tm and tm_hat is not None) else None

        pf_key = f"{p['sample']}__{p['accel_tag']}__{p['codec_config']}"
        per_frame_store[pf_key] = dict(
            sample=p["sample"],
            prompt_group=p["prompt_group"],
            stage=p["stage"],
            selector=p["selector"],
            mode=p["mode"],
            skip_ratio=p["skip_ratio"],
            codec_family=p["codec_family"],
            codec_config=p["codec_config"],
            **p.pop("per_frame"),
        )
        all_rows.append(p)

    all_rows.sort(
        key=lambda x: (
            x["codec_family"],
            x["stage"],
            x["mode"],
            x["selector"],
            x["skip_ratio"],
            x["sample"],
            x["bytes_full"],
        )
    )

    e2_rows = [r for r in all_rows if r["codec_family"] == "E2_I3"]
    lvc1_rows = [r for r in all_rows if r["codec_family"] == "LVC1"]

    if e2_rows:
        save_csv(B1_ROOT / "results/b1_main_rows.csv", e2_rows, fieldnames=MAIN_TABLE_COLUMNS)
    if lvc1_rows:
        save_csv(B1_ROOT / "results/b1_lvc1_control_rows.csv", lvc1_rows, fieldnames=MAIN_TABLE_COLUMNS)
    if all_rows:
        save_csv(B1_ROOT / "results/b1_all_rows_combined.csv", all_rows, fieldnames=MAIN_TABLE_COLUMNS)
    save_json(B1_ROOT / "results/b1_per_frame_metrics.json", per_frame_store)
    print(
        f"[Aggregate Done] E2 main rows={len(e2_rows)}, LVC1 control rows={len(lvc1_rows)}, "
        f"Codec-only baseline rows={len(baseline_rows)}.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decode-worker", type=str, default=None)
    parser.add_argument(
        "--stage",
        choices=["b1a_quick8", "b1a", "b1b_diag8", "b1b_full18", "b1c_quick6", "b1c_full18", "all"],
        default="all",
    )
    parser.add_argument("--include-lvc1-control", action="store_true")
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    if args.decode_worker:
        decode_worker(Path(args.decode_worker))
        return

    if not args.merge_only:
        evaluate_pairs(
            stage=args.stage,
            include_lvc1_control=args.include_lvc1_control,
            samples_override=args.samples,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
        )

    if args.num_shards == 1 or args.merge_only:
        aggregate_and_compute_matched_rate()


if __name__ == "__main__":
    main()
