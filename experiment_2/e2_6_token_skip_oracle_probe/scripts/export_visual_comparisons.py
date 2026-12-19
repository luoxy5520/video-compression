"""Export side-by-side MP4 comparison videos and frame-09 PNG grids for visual inspection."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_oracle_probe import (
    QualityEvaluator,
    SparseWanRunner,
    compute_oracle_active_indices,
    run_trajectory,
    WAN_CONFIGS,
    WanT2V,
)


def add_banner(frames_rgb: np.ndarray, title: str, subtitle: str = "", bar_h: int = 44) -> np.ndarray:
    """Add a crisp dark top banner with white text onto each frame (T, H, W, 3) uint8."""
    T, H, W, _ = frames_rgb.shape
    out = np.zeros((T, H + bar_h, W, 3), dtype=np.uint8)
    out[:, bar_h:, :, :] = frames_rgb

    # Render banner once
    banner = Image.new("RGB", (W, bar_h), (20, 22, 28))
    draw = ImageDraw.Draw(banner)
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font_main = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    draw.text((10, 3), title, fill=(255, 255, 255), font=font_main)
    if subtitle:
        draw.text((10, 24), subtitle, fill=(185, 225, 255), font=font_sub)

    banner_arr = np.asarray(banner, dtype=np.uint8)
    out[:, :bar_h, :, :] = banner_arr[None, :, :, :]
    return out


def write_mp4(frames_rgb: np.ndarray, path: Path, fps: int = 8):
    """Write (T, H, W, 3) uint8 RGB frames to high-quality H.264 MP4 (8 fps = 2x slow-mo for 17 frames = ~2.1s, easy to inspect!)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, _ = frames_rgb.shape
    # Ensure even dimensions for yuv420p
    if H % 2 != 0:
        frames_rgb = np.pad(frames_rgb, ((0, 0), (0, 1), (0, 0), (0, 0)))
        H += 1
    if W % 2 != 0:
        frames_rgb = np.pad(frames_rgb, ((0, 0), (0, 0), (0, 1), (0, 0)))
        W += 1
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "14", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    subprocess.run(cmd, input=frames_rgb.tobytes(), check=True)


def make_grid(panels, rows, cols, pad=6):
    """Arrange list of (T, H, W, 3) arrays into a (rows x cols) grid with dark padding."""
    T, H, W, _ = panels[0].shape
    grid_h = rows * H + (rows - 1) * pad
    grid_w = cols * W + (cols - 1) * pad
    canvas = np.full((T, grid_h, grid_w, 3), 12, dtype=np.uint8)
    for idx, p in enumerate(panels):
        r, c = divmod(idx, cols)
        y0 = r * (H + pad)
        x0 = c * (W + pad)
        canvas[:, y0 : y0 + H, x0 : x0 + W, :] = p
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", nargs="+", default=["sample_1024", "sample_1031", "sample_0020"])
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(4)
    records = {
        Path(r["path"]).parent.name: r
        for r in json.loads((PROJECT / "experiment_2/dataset_manifest.json").read_text())["records"]
        if r["role"] == "historical_development"
    }

    pipe = WanT2V(WAN_CONFIGS["t2v-1.3B"], "/mnt/data_hdd/models/Wan2.1-T2V-1.3B", t5_cpu=False)
    runner = SparseWanRunner(pipe.model)
    evaluator = QualityEvaluator(pipe.vae)

    pipe.text_encoder.model.cuda()
    u_raw = pipe.text_encoder([pipe.sample_neg_prompt], pipe.device)
    pipe.text_encoder.model.cpu()
    torch.cuda.empty_cache()

    vis_configs = [
        ("full", "full", 0.0, "Full 20-step (Ref)"),
        ("oracle_l2", "reuse_kv", 0.30, "30% Skip: Oracle-L2 + reuse_kv"),
        ("random", "reuse_kv", 0.30, "30% Skip: Random + reuse_kv"),
        ("oracle_l2", "active_only", 0.30, "30% Skip: Oracle-L2 + active_only"),
        ("oracle_l2", "reuse_kv", 0.50, "50% Skip: Oracle-L2 + reuse_kv"),
        ("random", "reuse_kv", 0.50, "50% Skip: Random + reuse_kv"),
    ]

    out_dir = ROOT / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    for sid in args.samples:
        r = records[sid]
        print(f"=== Rendering {sid}: {r['prompt'][:65]} ===", flush=True)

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

        z_full, t_full, v_history = run_trajectory(
            runner, r["seed"], ctx_c, ctx_u, mode="full", skip_start=10, record_v=True
        )
        ref_rgb = evaluator.decode(z_full)

        # Load recorded metrics from step1 per_sample JSONs so labels match exact reported numbers
        per_dir = ROOT / "results/per_sample" / sid
        panels = []
        raw_map = {}

        for selector, mode, skip_ratio, title in vis_configs:
            if selector == "full":
                rgb = ref_rgb
                sub = f"Baseline | Late k=10..20: {t_full['late_half_ms']:.0f}ms (1.00x)"
            else:
                idx_map = compute_oracle_active_indices(v_history, 10, skip_ratio, selector)
                z_sp, t_sp, _ = run_trajectory(
                    runner, r["seed"], ctx_c, ctx_u, mode=mode, indices_by_step=idx_map, skip_start=10
                )
                rgb = evaluator.decode(z_sp)
                tag = f"{selector}__{mode}__skip{int(round(skip_ratio * 100))}"
                m = json.loads((per_dir / f"{tag}.json").read_text())
                sub = (
                    f"PSNR-Y {m['psnr_y']:.2f}dB | LPIPS {m['lpips']:.4f} | "
                    f"DISTS {m['dists']:.4f} | Late {m['speedup_late_half']:.2f}x"
                )
            raw_map[(selector, mode, skip_ratio)] = (rgb, title, sub)
            panels.append(add_banner(rgb, title, sub))

        # 1. 2x3 grid MP4 (resized to 1280px wide? No, keep crisp half-res 416x240 per tile -> 1260x574 total, fast & sharp!)
        # Actually full 832x480 x 3 = 2496px wide, which is 2.5K and super crisp on Retina MacBook!
        grid6 = make_grid(panels, rows=2, cols=3, pad=8)
        write_mp4(grid6, out_dir / f"{sid}_grid6_compare.mp4", fps=args.fps)
        Image.fromarray(grid6[8]).save(out_dir / f"{sid}_frame09_grid6.png")

        # 2. 1x3 core comparison MP4: Full | 30% Oracle-L2 reuse_kv | 50% Oracle-L2 reuse_kv
        core3_panels = [panels[0], panels[1], panels[4]]
        core3 = make_grid(core3_panels, rows=1, cols=3, pad=8)
        write_mp4(core3, out_dir / f"{sid}_core3_compare.mp4", fps=args.fps)

        print(f"[{sid}] Exported grid6 MP4, core3 MP4, and frame09 PNG", flush=True)
        del v_history, ref_rgb, panels, grid6, core3
        torch.cuda.empty_cache()

    print("ALL VISUALS DONE", flush=True)


if __name__ == "__main__":
    main()
