"""Shared constants, prompt-group mapping, codec wrappers, and quality metrics for B1.

All historical experiment directories are strictly read-only.
All B1 outputs live under experiment_2/b1_codec_aware_acceleration/.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

B1_ROOT = Path(__file__).resolve().parents[1]
EXP2_ROOT = B1_ROOT.parent
PROJECT_ROOT = EXP2_ROOT.parent
E2_5_ROOT = EXP2_ROOT / "e2_5_intermediate_latent_probe"
E2_6_ROOT = EXP2_ROOT / "e2_6_token_skip_oracle_probe"
WAN_ROOT = Path("/home/luoxiangyu/Wan2.1")

LATENT_SHAPE = (1, 16, 5, 60, 104)
VIDEO_FRAMES = 17
VIDEO_H = 480
VIDEO_W = 832
VIDEO_FPS = 16.0
PIXELS_PER_VIDEO = VIDEO_FRAMES * VIDEO_H * VIDEO_W
VIDEO_DURATION_S = VIDEO_FRAMES / VIDEO_FPS

QUICK_SCREEN_6 = [
    "sample_0000",
    "sample_0020",
    "sample_1004",
    "sample_1024",
    "sample_1028",
    "sample_1032",
]
FAILURE_TAIL_2 = ["sample_1030", "sample_0023"]
DIAG_SAMPLES_8 = QUICK_SCREEN_6 + FAILURE_TAIL_2

PRIMARY_E2_CODECS = [
    ("I3_lambda16", EXP2_ROOT / "checkpoints/I3_lambda16.pt"),
    ("I3_lambda128", EXP2_ROOT / "checkpoints/I3_lambda128.pt"),
    ("I3_lambda1024", EXP2_ROOT / "checkpoints/I3_lambda1024.pt"),
]

# Independent mechanism control (Section 3.2 & 4.3): INT4/5/6 + INT3 lower bracket for non-extrapolated matched-rate support
LVC1_CONTROL_CODECS = [
    ("LVC1_INT3_none", dict(bits=3, granularity="channel", percentile=100, temporal="none")),
    ("LVC1_INT4_none", dict(bits=4, granularity="channel", percentile=100, temporal="none")),
    ("LVC1_INT5_none", dict(bits=5, granularity="channel", percentile=100, temporal="none")),
    ("LVC1_INT6_none", dict(bits=6, granularity="channel", percentile=100, temporal="none")),
]

STEP1_B1A_CONFIGS = [
    ("full", "full", 0.0),
    ("oracle_l2", "reuse_kv", 0.30),
    ("oracle_l2", "reuse_kv", 0.50),
]

STEP1_B1B_CONFIGS = [
    ("random", "reuse_kv", 0.30),
    ("random", "reuse_kv", 0.50),
    ("oracle_l2", "active_only", 0.30),
]

E25_B1C_CONFIGS = [
    ("e25_full", "step_full", 20),
    ("S_delta", "step_skip", 14),
    ("S_regrid", "step_regrid", 14),
]


def classify_prompt_group(prompt: str) -> str:
    p = prompt.lower()
    if "teacup" in p:
        return "static_teacup"
    if "cyclist" in p:
        return "occlusion_cyclist"
    if "red toy car" in p:
        return "linear_toy_car"
    if "metronome" in p:
        return "periodic_metronome"
    if "skater" in p:
        return "occlusion_skater"
    if "market stalls" in p:
        return "pan_market_stalls"
    raise ValueError(f"Unrecognized prompt category: {prompt}")


def load_dev_records(samples: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    manifest = json.loads((EXP2_ROOT / "dataset_manifest.json").read_text())
    records = []
    for r in manifest["records"]:
        if r["role"] != "historical_development":
            continue
        sid = Path(r["path"]).parent.name
        rec = dict(r)
        rec["sample"] = sid
        rec["prompt_group"] = classify_prompt_group(r["prompt"])
        records.append(rec)
    records.sort(key=lambda x: x["sample"])
    assert len(records) == 18, f"Expected 18 historical_development samples, found {len(records)}"
    if samples is not None:
        wanted = set(samples)
        records = [r for r in records if r["sample"] in wanted]
    return records


def config_tag(selector: str, mode: str, skip_ratio: float, skip_start: int = 10) -> str:
    if mode == "full" and selector == "full":
        return "step1_full"
    if selector == "e25_full":
        return "e25_full"
    if mode in ("step_skip", "step_regrid"):
        # Here skip_ratio stores effective steps (e.g. 14) or ratio; handle both cleanly
        if skip_ratio > 1.0:
            eff = int(round(skip_ratio))
        else:
            eff = int(round(20 * (1.0 - skip_ratio)))
        return f"e25__{selector}__steps{eff}"
    pct = int(round(skip_ratio * 100))
    return f"{selector}__{mode}__skip{pct}__start{skip_start}"


def step1_hist_tag(selector: str, mode: str, skip_ratio: float) -> str:
    if mode == "full":
        return "full"
    return f"{selector}__{mode}__skip{int(round(skip_ratio * 100))}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def save_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            out = {k: ("NA" if r.get(k) is None else r.get(k)) for k in cols}
            writer.writerow(out)
    tmp.replace(path)


def bytes_to_bpp(num_bytes: float) -> float:
    return float(8.0 * num_bytes / PIXELS_PER_VIDEO)


def bytes_to_kbps(num_bytes: float) -> float:
    return float(8.0 * num_bytes / VIDEO_DURATION_S / 1000.0)


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_e2_codec_module():
    return load_module_from_path("e2_frozen_codec", EXP2_ROOT / "codec.py")


def load_lvc1_module():
    return load_module_from_path("lvc1_uniform_codec", PROJECT_ROOT / "codec/lvc.py")


def compute_temporal_frame_diff_error(img_rgb: np.ndarray, ref_rgb: np.ndarray) -> float:
    """Frame-difference diagnostic (RMS error of normalized adjacent RGB frame differences)."""
    a = img_rgb.astype(np.float32) / 255.0
    b = ref_rgb.astype(np.float32) / 255.0
    da = a[1:] - a[:-1]
    db = b[1:] - b[:-1]
    return float(np.sqrt(np.mean((da - db) ** 2)))


class B1QualityEvaluator:
    """Exact full-resolution 17-frame 832x480 quality evaluator matching E2.5 / E2.6 Step 1."""

    def __init__(self, vae=None, device: str = "cuda"):
        import lpips
        from DISTS_pytorch import DISTS
        from pytorch_msssim import ssim

        self.vae = vae
        self.device = device
        self.ssim_fn = ssim
        self.lpips_fn = lpips.LPIPS(net="alex").eval().to(device).requires_grad_(False)
        self.dists_fn = DISTS().eval().to(device).requires_grad_(False)
        self.lpips_module_path = str(Path(lpips.__file__).resolve())
        self.lpips_weights_path = str(Path(lpips.__file__).parent / "weights/v0.1/alex.pth")
        self.lpips_weights_sha256 = sha256_file(Path(self.lpips_weights_path))

    def provenance_dict(self) -> Dict[str, Any]:
        import DISTS_pytorch
        import lpips
        import pytorch_msssim

        ff = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        return dict(
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            lpips_version= getattr(lpips, "__version__", "0.1.4"),
            lpips_net="AlexNet v0.1, input normalized to [-1, 1], full 832x480, mean over 17 frames",
            lpips_weights_sha256=self.lpips_weights_sha256,
            dists_version=getattr(DISTS_pytorch, "__version__", "0.1"),
            dists_spec="VGG16 DISTS_pytorch, input normalized to [0, 1], full 832x480, mean over 17 frames",
            ssim_version=getattr(pytorch_msssim, "__version__", "1.0.0"),
            ssim_spec="pytorch_msssim.ssim(data_range=255, size_average=True) on uint8->float32 RGB, mean over 17 frames",
            psnr_y_spec="FFmpeg rawvideo rgb24 -> yuv420p (in_range=full:out_range=limited:out_color_matrix=bt709), full-video Y MSE -> 10*log10(255^2/max(mse,1e-30))",
            rgb_range="uint8 [0, 255], decoded from ((vae.decode(z).float().clamp(-1,1)+1)*127.5).round().byte()",
            resolution="17x480x832 @ 16fps",
            ffmpeg_version=ff,
        )

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor | np.ndarray) -> np.ndarray:
        if self.vae is None:
            raise RuntimeError("VAE model was not initialized in B1QualityEvaluator")
        if isinstance(z, np.ndarray):
            z_t = torch.from_numpy(z).float()
        else:
            z_t = z.float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v = self.vae.decode([z_t.reshape(16, 5, 60, 104).to(self.device)])[0]
        rgb = ((v.float().clamp(-1, 1) + 1.0) * 127.5).round().byte()
        return rgb.permute(1, 2, 3, 0).contiguous().cpu().numpy()

    @staticmethod
    def to_yuv_y(rgb: np.ndarray) -> np.ndarray:
        raw = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{VIDEO_W}x{VIDEO_H}", "-r", "16", "-i", "pipe:0",
                "-vf", "scale=in_range=full:out_range=limited:out_color_matrix=bt709",
                "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1",
            ],
            input=rgb.tobytes(),
            capture_output=True,
            check=True,
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(VIDEO_FRAMES, -1)[:, : VIDEO_H * VIDEO_W].astype(np.float64)

    @torch.no_grad()
    def compare_rgb(self, ref_rgb: np.ndarray, img_rgb: np.ndarray,
                    ref_y_cache: Optional[np.ndarray] = None,
                    img_y_cache: Optional[np.ndarray] = None) -> Dict[str, Any]:
        assert ref_rgb.shape == (VIDEO_FRAMES, VIDEO_H, VIDEO_W, 3)
        assert img_rgb.shape == (VIDEO_FRAMES, VIDEO_H, VIDEO_W, 3)

        ya = ref_y_cache if ref_y_cache is not None else self.to_yuv_y(ref_rgb)
        yb = img_y_cache if img_y_cache is not None else self.to_yuv_y(img_rgb)

        def psnr(mse_val: float) -> float:
            return float(10.0 * math.log10(255.0 ** 2 / max(float(mse_val), 1e-30)))

        # Batch all 17 frames on A100 GPU for fast & exact per-frame evaluation
        a = torch.from_numpy(ref_rgb).permute(0, 3, 1, 2).float().to(self.device)
        b = torch.from_numpy(img_rgb).permute(0, 3, 1, 2).float().to(self.device)

        ss_frames: List[float] = []
        lp_frames: List[float] = []
        ds_frames: List[float] = []
        for t in range(VIDEO_FRAMES):
            at = a[t : t + 1]
            bt = b[t : t + 1]
            ss_frames.append(float(self.ssim_fn(at, bt, data_range=255, size_average=True).item()))
            lp_frames.append(float(self.lpips_fn(at / 127.5 - 1.0, bt / 127.5 - 1.0).item()))
            ds_frames.append(float(self.dists_fn(at / 255.0, bt / 255.0).item()))

        temp_err = compute_temporal_frame_diff_error(img_rgb, ref_rgb)
        return dict(
            psnr_y=psnr(float(np.mean((ya - yb) ** 2))),
            psnr_rgb=psnr(float(np.mean((ref_rgb.astype(np.float64) - img_rgb.astype(np.float64)) ** 2))),
            ssim=float(np.mean(ss_frames)),
            lpips=float(np.mean(lp_frames)),
            dists=float(np.mean(ds_frames)),
            temporal_error=temp_err,
            lpips_frames=lp_frames,
            dists_frames=ds_frames,
            ssim_frames=ss_frames,
        )


def find_pareto_frontier_min_distortion(points: Sequence[Tuple[float, float, str]]) -> Tuple[List[Tuple[float, float, str]], List[str]]:
    """Given list of (bytes, distortion_lower_is_better, name), return:
      - Pareto non-dominated frontier sorted by strictly increasing bytes and strictly decreasing distortion
      - List of dominated point names (larger/equal bytes AND larger/equal distortion than another point).
    """
    dominated = []
    for i, (bi, di, ni) in enumerate(points):
        is_dom = False
        for j, (bj, dj, nj) in enumerate(points):
            if i == j:
                continue
            if bj <= bi and dj <= di and (bj < bi or dj < di):
                is_dom = True
                break
        if is_dom:
            dominated.append(ni)
    frontier = [p for p in sorted(points, key=lambda x: (x[0], x[1])) if p[2] not in set(dominated)]
    return frontier, dominated


def interpolate_matched_rate_distortion(
    frontier: Sequence[Tuple[float, float, str]],
    target_bytes: float,
) -> Tuple[Optional[float], bool, Optional[str]]:
    """Log-Bytes linear interpolation strictly within adjacent non-dominated points (no extrapolation)."""
    if len(frontier) < 2:
        return None, False, "insufficient_non_dominated_points"
    b_min = frontier[0][0]
    b_max = frontier[-1][0]
    if target_bytes < b_min or target_bytes > b_max:
        return None, False, "out_of_baseline_rate_range"

    for i in range(len(frontier) - 1):
        b0, d0, n0 = frontier[i]
        b1, d1, n1 = frontier[i + 1]
        if b0 <= target_bytes <= b1:
            if abs(b1 - b0) < 1e-12:
                return float(0.5 * (d0 + d1)), True, f"{n0}=={n1}"
            w = (math.log(target_bytes) - math.log(b0)) / (math.log(b1) - math.log(b0))
            val = float(d0 + w * (d1 - d0))
            return val, True, f"{n0}..{n1}"
    return None, False, "no_bracket_found"
