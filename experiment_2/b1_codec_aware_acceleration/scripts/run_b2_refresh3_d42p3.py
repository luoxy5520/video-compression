"""B2 Single-Variable Follow-Up:
  1. DiT side: Fixed 30% skip (reuse_kv + Oracle-L2, k=10..20), periodic full KV/output refresh every 3 steps (k in {13, 16, 19}).
  2. Codec side: Converged D42 P3 family (P3_D42_low1000, P3_D42_1000, P3_D42_high1000) with real .tpe1 bitstreams & independent subprocess decode.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b1 import (
    B1QualityEvaluator,
    B1_ROOT,
    E2_6_ROOT,
    EXP2_ROOT,
    LATENT_SHAPE,
    WAN_ROOT,
    bytes_to_bpp,
    bytes_to_kbps,
    find_pareto_frontier_min_distortion,
    interpolate_matched_rate_distortion,
    load_dev_records,
    save_csv,
    save_json,
    sha256_file,
)

TD_SCRIPTS = EXP2_ROOT / "training_diagnosis/scripts"
D42_P3_CODECS = [
    ("P3_D42_low1000", EXP2_ROOT / "training_diagnosis/checkpoints/extensions/P3_D42_low1000/P3.pt"),
    ("P3_D42_1000", EXP2_ROOT / "training_diagnosis/checkpoints/extensions/P3_D42_1000/P3.pt"),
    ("P3_D42_high1000", EXP2_ROOT / "training_diagnosis/checkpoints/extensions/P3_D42_high1000/P3.pt"),
]
REFRESH_STEPS = {13, 16, 19}


def decode_tpe1_worker(batch_json: Path) -> None:
    """Independent subprocess decoder for D42 P3 .tpe1 bitstreams."""
    torch.set_num_threads(4)
    sys.path.insert(0, str(TD_SCRIPTS))
    from temporal_entropy_model import load_temporal, sha as td_sha

    jobs = json.loads(batch_json.read_text())
    loaded: Dict[str, Any] = {}
    timings: Dict[str, float] = {}
    for j in jobs:
        ckpt = j["checkpoint"]
        if ckpt not in loaded:
            m, _ = load_temporal(Path(ckpt))
            loaded[ckpt] = (m.eval().requires_grad_(False), td_sha(Path(ckpt)))
        model, model_id = loaded[ckpt]
        assert model_id == j["checkpoint_sha256"]
        t0 = time.perf_counter()
        _, rec_t = model.decompress_video(Path(j["stream"]), model_id)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rec_np = rec_t.permute(1, 0, 2, 3)[None].float().numpy()
        assert rec_np.shape == LATENT_SHAPE and np.isfinite(rec_np).all(), f"Unexpected shape: {rec_np.shape}"
        np.save(j["output"], rec_np)
        timings[j["job_id"]] = dt_ms
    save_json(batch_json.with_suffix(".timings.json"), timings)


@torch.no_grad()
def run_refresh_trajectory(runner, seed: int, ctx_c, ctx_u, indices_by_step: Dict[int, torch.Tensor], refresh_steps: set[int]):
    from run_oracle_probe import make_scheduler

    s = make_scheduler(20)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn((16, 5, 60, 104), device="cuda", dtype=torch.float32, generator=gen)[None]

    n_blocks = len(runner.model.blocks)
    kv_c = [None] * n_blocks
    kv_u = [None] * n_blocks
    prev_c, prev_u = None, None
    step_ms = []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, t in enumerate(s.timesteps):
            k = i + 1
            active_idx = None
            if k >= 10 and k not in refresh_steps:
                active_idx = indices_by_step[k]

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            use_kv_c = kv_c if k >= 9 else None
            use_kv_u = kv_u if k >= 9 else None

            vc, tok_c = runner.forward_step(
                z[0], t[None], ctx_c, active_idx=active_idx, mode="reuse_kv",
                prev_out_tokens=prev_c, kv_cache=use_kv_c,
            )
            vu, tok_u = runner.forward_step(
                z[0], t[None], ctx_u, active_idx=active_idx, mode="reuse_kv",
                prev_out_tokens=prev_u, kv_cache=use_kv_u,
            )
            prev_c, prev_u = tok_c, tok_u
            v_cfg = vu + 6.0 * (vc - vu)
            z = s.step(v_cfg[None], t, z, return_dict=False, generator=gen)[0]
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1000.0)

    return z.float().cpu().reshape(*LATENT_SHAPE), dict(
        denoising_ms=float(sum(step_ms)),
        early_half_ms=float(sum(step_ms[:9])),
        late_half_ms=float(sum(step_ms[9:])),
    )


def export_refresh3_shard(shard_id: int, num_shards: int) -> None:
    sys.path[:0] = [str(E2_6_ROOT / "scripts"), str(WAN_ROOT), str(WAN_ROOT / "experiments/baseline17")]
    from run_oracle_probe import (
        SparseWanRunner,
        WAN_CONFIGS,
        WanT2V,
        compute_oracle_active_indices,
        run_trajectory,
    )

    records = [r for idx, r in enumerate(load_dev_records()) if idx % num_shards == shard_id]
    print(f"[B2 Export Shard {shard_id}/{num_shards}] samples={[r['sample'] for r in records]}", flush=True)

    pipe = WanT2V(WAN_CONFIGS["t2v-1.3B"], "/mnt/data_hdd/models/Wan2.1-T2V-1.3B", t5_cpu=False)
    runner = SparseWanRunner(pipe.model)
    evaluator = B1QualityEvaluator(vae=pipe.vae, device="cuda")

    pipe.text_encoder.model.cuda()
    u_raw = pipe.text_encoder([pipe.sample_neg_prompt], pipe.device)
    pipe.text_encoder.model.cpu()
    torch.cuda.empty_cache()

    for r in records:
        sid = r["sample"]
        out_dir = B1_ROOT / "results/exported_b2" / sid / "oracle_l2__reuse_kv__skip30__refresh3"
        if (out_dir / "final_latent.pt").exists() and (out_dir / "rgb.npy").exists() and (out_dir / "meta.json").exists():
            print(f"[B2 Export] {sid}: CACHED", flush=True)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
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

        # Warmup / obtain v_history from full trajectory
        z_full, t_full, v_history = run_trajectory(runner, r["seed"], ctx_c, ctx_u, mode="full", skip_start=10, record_v=True)
        idx_map = compute_oracle_active_indices(v_history, 10, 0.30, "oracle_l2")
        z_ref3, t_ref3 = run_refresh_trajectory(runner, r["seed"], ctx_c, ctx_u, idx_map, REFRESH_STEPS)

        v_rgb = np.load(B1_ROOT / "results/exported" / sid / "step1_full/rgb.npy")
        v_y = evaluator.to_yuv_y(v_rgb)
        va_rgb = evaluator.decode_latent(z_ref3)
        q = evaluator.compare_rgb(v_rgb, va_rgb, ref_y_cache=v_y)

        torch.save(z_ref3, out_dir / "final_latent.pt")
        np.save(out_dir / "rgb.npy", va_rgb)
        save_json(
            out_dir / "meta.json",
            dict(
                sample=sid,
                prompt_group=r["prompt_group"],
                seed=r["seed"],
                refresh_steps=sorted(REFRESH_STEPS),
                skip_ratio=0.30,
                A_lpips=q["lpips"],
                A_dists=q["dists"],
                A_psnr_y=q["psnr_y"],
                A_ssim=q["ssim"],
                temporal_error_A=q["temporal_error"],
                full_denoising_ms=t_full["denoising_ms"],
                refresh3_denoising_ms=t_ref3["denoising_ms"],
                refresh3_late_half_ms=t_ref3["late_half_ms"],
            ),
        )
        print(
            f"[B2 Export] {sid}: A_LPIPS={q['lpips']:.4f}, PSNR-Y={q['psnr_y']:.2f} dB, "
            f"DiT={t_ref3['denoising_ms']:.1f}ms ({t_full['denoising_ms']/t_ref3['denoising_ms']:.2f}x)",
            flush=True,
        )
        del v_history, va_rgb
        torch.cuda.empty_cache()


def evaluate_d42_p3() -> None:
    sys.path[:0] = [str(TD_SCRIPTS), str(WAN_ROOT)]
    from temporal_entropy_model import load_temporal, sha as td_sha
    from wan.modules.vae import WanVAE

    vae = WanVAE(vae_pth="/mnt/data_hdd/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth", device="cuda")
    evaluator = B1QualityEvaluator(vae=vae, device="cuda")

    models = {}
    for cname, ckpt in D42_P3_CODECS:
        m, _ = load_temporal(ckpt)
        models[cname] = (ckpt, m.eval().requires_grad_(False), td_sha(ckpt))

    records = load_dev_records()
    cache_root = B1_ROOT / "results/b2_d42p3_cache"
    rows: List[Dict[str, Any]] = []
    baseline_rows: List[Dict[str, Any]] = []

    for r in records:
        sid = r["sample"]
        z_f = torch.load(B1_ROOT / "results/exported" / sid / "step1_full/final_latent.pt", map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE)
        v_rgb = np.load(B1_ROOT / "results/exported" / sid / "step1_full/rgb.npy")
        v_y = evaluator.to_yuv_y(v_rgb)

        ref3_dir = B1_ROOT / "results/exported_b2" / sid / "oracle_l2__reuse_kv__skip30__refresh3"
        z_a = torch.load(ref3_dir / "final_latent.pt", map_location="cpu", weights_only=True).float().reshape(*LATENT_SHAPE)
        va_rgb = np.load(ref3_dir / "rgb.npy")
        meta_a = json.loads((ref3_dir / "meta.json").read_text())

        sdir = cache_root / sid
        sdir.mkdir(parents=True, exist_ok=True)
        jobs = []
        enc_info = {}

        for tag, z_t in [("step1_full", z_f), ("refresh3_30", z_a)]:
            x_seq = z_t[0].permute(1, 0, 2, 3).contiguous()  # (5, 16, 60, 104)
            for cname, (ckpt, model, model_id) in models.items():
                sp = sdir / f"{tag}__{cname}.tpe1"
                rec_p = sdir / f"{tag}__{cname}_rec.npy"
                t0 = time.perf_counter()
                st = model.compress_video(x_seq, sp, model_id)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                enc_info[(tag, cname)] = dict(
                    bytes=int(st["actual_bytes"]),
                    encode_ms=enc_ms,
                    checkpoint_sha256=model_id,
                    stream=str(sp),
                    rec_path=str(rec_p),
                )
                jobs.append(
                    dict(
                        job_id=f"{sid}__{tag}__{cname}",
                        checkpoint=str(ckpt),
                        checkpoint_sha256=model_id,
                        stream=str(sp),
                        output=str(rec_p),
                    )
                )

        jobs_file = sdir / "decode_jobs.json"
        save_json(jobs_file, jobs)
        subprocess.run([sys.executable, __file__, "--decode-worker", str(jobs_file)], check=True)
        dec_timings = json.loads(jobs_file.with_suffix(".timings.json").read_text())

        # Decode U_c and U_ac via frozen Wan VAE and compute four-corner metrics
        u_c_data = {}
        frontier_pts = []
        for cname, _ in D42_P3_CODECS:
            ei = enc_info[("step1_full", cname)]
            rec_c = np.load(ei["rec_path"])
            u_c_rgb = evaluator.decode_latent(rec_c)
            u_c_y = evaluator.to_yuv_y(u_c_rgb)
            c_q = evaluator.compare_rgb(v_rgb, u_c_rgb, ref_y_cache=v_y, img_y_cache=u_c_y)
            u_c_data[cname] = (u_c_rgb, u_c_y, rec_c, c_q, ei)
            frontier_pts.append((ei["bytes"], c_q["lpips"], cname))
            baseline_rows.append(
                dict(
                    sample=sid,
                    prompt_group=r["prompt_group"],
                    codec_config=cname,
                    bytes_full=ei["bytes"],
                    kbps_full=bytes_to_kbps(ei["bytes"]),
                    C=c_q["lpips"],
                    C_psnr_y=c_q["psnr_y"],
                    C_dists=c_q["dists"],
                    latent_mse_C=float(np.mean((rec_c - z_f.numpy()) ** 2)),
                )
            )

        fr_lp, _ = find_pareto_frontier_min_distortion(frontier_pts)

        for cname, _ in D42_P3_CODECS:
            u_c_rgb, u_c_y, rec_c, c_q, ei_c = u_c_data[cname]
            ei_a = enc_info[("refresh3_30", cname)]
            rec_ac = np.load(ei_a["rec_path"])
            u_ac_rgb = evaluator.decode_latent(rec_ac)
            u_ac_y = evaluator.to_yuv_y(u_ac_rgb)

            m_q = evaluator.compare_rgb(u_c_rgb, u_ac_rgb, ref_y_cache=u_c_y, img_y_cache=u_ac_y)
            t_q = evaluator.compare_rgb(v_rgb, u_ac_rgb, ref_y_cache=v_y, img_y_cache=u_ac_y)

            A_val = float(meta_a["A_lpips"])
            C_val = float(c_q["lpips"])
            M_val = float(m_q["lpips"])
            T_val = float(t_q["lpips"])
            rho_val = float(M_val / A_val) if A_val > 1e-6 else None
            delta_val = float(T_val - C_val)

            c_hat, mr_valid, mr_br = interpolate_matched_rate_distortion(fr_lp, float(ei_a["bytes"]))
            mr_delta = float(T_val - c_hat) if (mr_valid and c_hat is not None) else None

            rows.append(
                dict(
                    sample=sid,
                    prompt_group=r["prompt_group"],
                    codec_config=cname,
                    A=A_val,
                    C=C_val,
                    M=M_val,
                    T=T_val,
                    rho=rho_val,
                    Delta=delta_val,
                    bytes_full=ei_c["bytes"],
                    bytes_accel=ei_a["bytes"],
                    kbps_full=bytes_to_kbps(ei_c["bytes"]),
                    kbps_accel=bytes_to_kbps(ei_a["bytes"]),
                    matched_rate_valid=mr_valid,
                    matched_rate_delta=mr_delta,
                    matched_rate_bracket=mr_br,
                    C_psnr_y=c_q["psnr_y"],
                    T_psnr_y=t_q["psnr_y"],
                    Delta_psnr_y=float(t_q["psnr_y"] - c_q["psnr_y"]),
                    latent_mse_accel_self=float(np.mean((rec_ac - z_a.numpy()) ** 2)),
                    encode_ms_accel=ei_a["encode_ms"],
                    decode_ms_accel=float(dec_timings[f"{sid}__refresh3_30__{cname}"]),
                )
            )
        print(f"[B2 Eval] {sid} DONE (A={meta_a['A_lpips']:.4f})", flush=True)

    save_csv(B1_ROOT / "results/b2_refresh3_d42p3_rows.csv", rows)
    save_csv(B1_ROOT / "results/b2_d42p3_baselines.csv", baseline_rows)

    # Bootstrap summary
    rng = np.random.default_rng(20261209)
    summary = []
    for cname, _ in D42_P3_CODECS:
        sub = [x for x in rows if x["codec_config"] == cname]
        rhos = np.array([x["rho"] for x in sub if x["rho"] is not None], dtype=np.float64)
        deltas = np.array([x["Delta"] for x in sub], dtype=np.float64)
        mr_vals = np.array([x["matched_rate_delta"] for x in sub if x["matched_rate_valid"] and x["matched_rate_delta"] is not None], dtype=np.float64)

        def bci(arr):
            if len(arr) == 0:
                return (None, None, None)
            idx = rng.integers(0, len(arr), size=(10000, len(arr)))
            ms = np.mean(arr[idx], axis=1)
            return (float(np.mean(arr)), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5)))

        rm, rlo, rhi = bci(rhos)
        dm, dlo, dhi = bci(deltas)
        mm, mlo, mhi = bci(mr_vals)
        summary.append(
            dict(
                codec_config=cname,
                n=len(sub),
                kbps_full_mean=float(np.mean([x["kbps_full"] for x in sub])),
                kbps_accel_mean=float(np.mean([x["kbps_accel"] for x in sub])),
                A_mean=float(np.mean([x["A"] for x in sub])),
                C_mean=float(np.mean([x["C"] for x in sub])),
                M_mean=float(np.mean([x["M"] for x in sub])),
                T_mean=float(np.mean([x["T"] for x in sub])),
                rho_mean=rm,
                rho_ci=[rlo, rhi],
                Delta_mean=dm,
                Delta_ci=[dlo, dhi],
                mr_valid_n=len(mr_vals),
                mr_delta_mean=mm,
                mr_delta_ci=[mlo, mhi],
                C_psnr_y_mean=float(np.mean([x["C_psnr_y"] for x in sub])),
                T_psnr_y_mean=float(np.mean([x["T_psnr_y"] for x in sub])),
                max_self_latent_mse=float(np.max([x["latent_mse_accel_self"] for x in sub])),
            )
        )
    save_json(B1_ROOT / "results/b2_refresh3_d42p3_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["export", "eval"], required=False)
    p.add_argument("--decode-worker", type=str, default=None)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()

    if args.decode_worker:
        decode_tpe1_worker(Path(args.decode_worker))
        return
    if args.mode == "export":
        export_refresh3_shard(args.shard_id, args.num_shards)
    elif args.mode == "eval":
        evaluate_d42_p3()


if __name__ == "__main__":
    main()
