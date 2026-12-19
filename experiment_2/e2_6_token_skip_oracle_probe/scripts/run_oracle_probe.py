"""Step 1 Zero-Training Upper-Bound Probe: Oracle Token Skipping in DiT Late Steps (k=10..20).

Measures PSNR-Y, SSIM, LPIPS, DISTS, and real synchronized GPU inference latency (ms)
on the 18 historical_development samples of Wan2.1-T2V-1.3B (832x480, 17 frames, 20 steps).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
E2_5_ROOT = PROJECT / "experiment_2/e2_5_intermediate_latent_probe"
WAN = Path("/home/luoxiangyu/Wan2.1")
sys.path[:0] = [str(WAN), str(WAN / "experiments/baseline17")]

from wan.configs import WAN_CONFIGS
from wan.modules.model import sinusoidal_embedding_1d
from wan.text2video import FlowUniPCMultistepScheduler, WanT2V


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def make_scheduler(n=20):
    s = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    s.set_timesteps(n, device="cuda", shift=8)
    return s


def precompute_rope_freqs(freqs, f, h, w):
    """Precompute flattened 3D RoPE multipliers of shape (F*H*W, 1, c) in complex128."""
    c = freqs.size(1)
    parts = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_3d = torch.cat([
        parts[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        parts[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        parts[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1)
    return freqs_3d.contiguous()


@torch.amp.autocast("cuda", enabled=False)
def apply_rope_indexed(x, freqs_sel):
    """Apply precomputed RoPE multipliers (L, 1, c) to x of shape (1, L, n, d)."""
    seq_len, n = x.size(1), x.size(2)
    x_c = torch.view_as_complex(x[0].to(torch.float64).reshape(seq_len, n, -1, 2))
    out = torch.view_as_real(x_c * freqs_sel).flatten(2).unsqueeze(0).float()
    return out


def fast_sdpa(q, k, v):
    """Unmasked PyTorch SDPA (uses FlashAttention-2 on A100 bf16) for batch=1."""
    orig_dtype = q.dtype
    q_t = q.transpose(1, 2).to(torch.bfloat16)
    k_t = k.transpose(1, 2).to(torch.bfloat16)
    v_t = v.transpose(1, 2).to(torch.bfloat16)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=None, dropout_p=0.0)
    return out.transpose(1, 2).to(orig_dtype).contiguous()


class SparseWanRunner:
    """Executes WanModel with optional token skipping (active_only or reuse_kv) without modifying Wan2.1."""

    def __init__(self, model):
        self.model = model
        self.grid = (5, 30, 52)
        self.seq_len = 5 * 30 * 52  # 7800
        self.grid_sizes = torch.tensor([list(self.grid)], dtype=torch.long)
        self.freqs_full = None

    def _ensure_freqs(self, device):
        if self.model.freqs.device != device:
            self.model.freqs = self.model.freqs.to(device)
        if self.freqs_full is None or self.freqs_full.device != device:
            self.freqs_full = precompute_rope_freqs(self.model.freqs, *self.grid).to(device)

    @torch.no_grad()
    def encode_context(self, context_list):
        m = self.model
        return m.text_embedding(
            torch.stack([
                torch.cat([u, u.new_zeros(m.text_len - u.size(0), u.size(1))])
                for u in context_list
            ])
        )

    @torch.no_grad()
    def forward_step(self, z_in, t, ctx_emb, active_idx=None, mode="full",
                     prev_out_tokens=None, kv_cache=None):
        """Run one DiT forward (cond or uncond).

        Args:
            z_in: Tensor (16, 5, 60, 104)
            t: Tensor (1,)
            ctx_emb: Pre-encoded text embedding (1, 512, dim)
            active_idx: Optional sorted 1D LongTensor of active token indices in [0, 7800).
                        If None, runs full 7800 tokens (and populates kv_cache if list passed).
            mode: 'full', 'active_only', or 'reuse_kv'
            prev_out_tokens: Tensor (1, 7800, 64) cached from previous step (used when active_idx is not None)
            kv_cache: Optional list of length num_blocks holding [k_full, v_full] in bf16 for reuse_kv

        Returns:
            out_video: Tensor (16, 5, 60, 104) float32
            out_tokens: Tensor (1, 7800, 64) float32
        """
        m = self.model
        device = m.patch_embedding.weight.device
        self._ensure_freqs(device)

        # Patchify -> (1, 7800, dim)
        x = m.patch_embedding(z_in.unsqueeze(0))
        x = x.flatten(2).transpose(1, 2)

        # Time embeddings
        with torch.amp.autocast("cuda", dtype=torch.float32):
            e = m.time_embedding(sinusoidal_embedding_1d(m.freq_dim, t).float())
            e0 = m.time_projection(e).unflatten(1, (6, m.dim))

        is_sparse = active_idx is not None and active_idx.numel() < self.seq_len
        if is_sparse:
            x = x[:, active_idx, :]
            freqs_sel = self.freqs_full[active_idx]
        else:
            freqs_sel = self.freqs_full

        for bi, block in enumerate(m.blocks):
            with torch.amp.autocast("cuda", dtype=torch.float32):
                eb = (block.modulation + e0).chunk(6, dim=1)

            # Self-Attention
            h = block.norm1(x).float() * (1 + eb[1]) + eb[0]
            sa = block.self_attn
            b, s, n, d = h.shape[0], h.shape[1], sa.num_heads, sa.head_dim
            q = sa.norm_q(sa.q(h)).view(b, s, n, d)
            k = sa.norm_k(sa.k(h)).view(b, s, n, d)
            v = sa.v(h).view(b, s, n, d)

            q_rope = apply_rope_indexed(q, freqs_sel)
            k_rope = apply_rope_indexed(k, freqs_sel)

            if mode == "reuse_kv" and kv_cache is not None:
                if not is_sparse:
                    k_bf = k_rope.to(torch.bfloat16)
                    v_bf = v.to(torch.bfloat16)
                    kv_cache[bi] = (k_bf, v_bf)
                    attn_out = fast_sdpa(q_rope, k_bf, v_bf)
                else:
                    k_full, v_full = kv_cache[bi]
                    k_full[:, active_idx] = k_rope.to(torch.bfloat16)
                    v_full[:, active_idx] = v.to(torch.bfloat16)
                    attn_out = fast_sdpa(q_rope, k_full, v_full)
            else:
                attn_out = fast_sdpa(q_rope, k_rope, v)

            y = sa.o(attn_out.flatten(2))
            with torch.amp.autocast("cuda", dtype=torch.float32):
                x = x + y * eb[2]

            # Cross-Attention
            ca = block.cross_attn
            hc = block.norm3(x)
            qc = ca.norm_q(ca.q(hc)).view(b, -1, ca.num_heads, ca.head_dim)
            kc = ca.norm_k(ca.k(ctx_emb)).view(b, -1, ca.num_heads, ca.head_dim)
            vc = ca.v(ctx_emb).view(b, -1, ca.num_heads, ca.head_dim)
            ca_out = fast_sdpa(qc, kc, vc).flatten(2)
            x = x + ca.o(ca_out)

            # FFN
            y_ffn = block.ffn(block.norm2(x).float() * (1 + eb[4]) + eb[3])
            with torch.amp.autocast("cuda", dtype=torch.float32):
                x = x + y_ffn * eb[5]

        # Head
        out_act = m.head(x, e).float()

        if is_sparse:
            out_tokens = prev_out_tokens.clone()
            out_tokens[:, active_idx, :] = out_act
        else:
            out_tokens = out_act

        out_video = m.unpatchify(out_tokens, self.grid_sizes)[0].float()
        return out_video, out_tokens


class QualityEvaluator:
    def __init__(self, vae):
        import lpips
        from DISTS_pytorch import DISTS
        from pytorch_msssim import ssim

        self.vae = vae
        self.ssim = ssim
        self.lpips = lpips.LPIPS(net="alex").eval().cuda().requires_grad_(False)
        self.dists = DISTS().eval().cuda().requires_grad_(False)

    @torch.no_grad()
    def decode(self, z):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v = self.vae.decode([z.reshape(16, 5, 60, 104).cuda()])[0]
        return ((v.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).contiguous().cpu().numpy()

    @staticmethod
    def to_yuv_y(rgb):
        raw = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "832x480", "-r", "16", "-i", "pipe:0",
                "-vf", "scale=in_range=full:out_range=limited:out_color_matrix=bt709",
                "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1",
            ],
            input=rgb.tobytes(),
            capture_output=True,
            check=True,
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(17, -1)[:, : 480 * 832].astype(np.float64)

    @torch.no_grad()
    def compare(self, ref, img):
        ya = self.to_yuv_y(ref)
        yb = self.to_yuv_y(img)

        def psnr(mse):
            return float(10 * math.log10(255.0 ** 2 / max(float(mse), 1e-30)))

        ss, lp, ds = [], [], []
        for ra, rb in zip(ref, img):
            a = torch.from_numpy(ra.copy()).permute(2, 0, 1)[None].float().cuda()
            b = torch.from_numpy(rb.copy()).permute(2, 0, 1)[None].float().cuda()
            ss.append(self.ssim(a, b, data_range=255, size_average=True).item())
            lp.append(self.lpips(a / 127.5 - 1.0, b / 127.5 - 1.0).item())
            ds.append(self.dists(a / 255.0, b / 255.0).item())

        return dict(
            psnr_y=psnr(np.mean((ya - yb) ** 2)),
            psnr_rgb=psnr(np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)),
            ssim=float(np.mean(ss)),
            lpips=float(np.mean(lp)),
            dists=float(np.mean(ds)),
        )


def compute_oracle_active_indices(v_full_steps, skip_start, skip_ratio, selector, seq_len=7800):
    """Precompute active_idx (sorted LongTensor on CUDA) for each step k in [skip_start..20].

    Uses residual-aware reference tracking: compares v_full[k] against v_cached_ref
    (the velocity from the last step each token was actually updated).
    """
    n_keep = int(round(seq_len * (1.0 - skip_ratio)))
    indices_by_step = {}
    # At step skip_start - 1 (k=9), all tokens were computed
    v_cached = v_full_steps[skip_start - 2].cuda()  # 0-indexed: k=9 -> idx 8

    for k in range(skip_start, 21):
        v_cur = v_full_steps[k - 1].cuda()  # (7800, 64)
        if selector == "oracle_l2":
            scores = (v_cur - v_cached).norm(dim=-1)
            active = torch.topk(scores, k=n_keep, largest=True, sorted=False).indices
            active = torch.sort(active).values
        elif selector == "oracle_cos":
            cos = F.cosine_similarity(v_cur, v_cached, dim=-1, eps=1e-8)
            scores = 1.0 - cos
            active = torch.topk(scores, k=n_keep, largest=True, sorted=False).indices
            active = torch.sort(active).values
        elif selector == "random":
            g = torch.Generator(device="cpu").manual_seed(1000 + k * 31 + int(round(skip_ratio * 100)))
            perm = torch.randperm(seq_len, generator=g)[:n_keep]
            active = torch.sort(perm).values.cuda()
        else:
            raise ValueError(f"Unknown selector: {selector}")

        v_cached[active] = v_cur[active]
        indices_by_step[k] = active

    return indices_by_step


@torch.no_grad()
def run_trajectory(runner: SparseWanRunner, seed: int, ctx_c, ctx_u,
                   mode="full", indices_by_step=None, skip_start=10, record_v=False):
    s = make_scheduler(20)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn((16, 5, 60, 104), device="cuda", dtype=torch.float32, generator=gen)[None]

    n_blocks = len(runner.model.blocks)
    kv_c = [None] * n_blocks if mode == "reuse_kv" else None
    kv_u = [None] * n_blocks if mode == "reuse_kv" else None
    prev_c, prev_u = None, None
    v_history = [] if record_v else None
    step_ms = []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, t in enumerate(s.timesteps):
            k = i + 1
            active_idx = None
            if mode != "full" and k >= skip_start:
                active_idx = indices_by_step[k]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            # Only populate KV cache on step skip_start - 1 (and update during sparse steps)
            use_kv_c = kv_c if (mode == "reuse_kv" and k >= skip_start - 1) else None
            use_kv_u = kv_u if (mode == "reuse_kv" and k >= skip_start - 1) else None

            vc, tok_c = runner.forward_step(
                z[0], t[None], ctx_c, active_idx=active_idx, mode=mode,
                prev_out_tokens=prev_c, kv_cache=use_kv_c,
            )
            vu, tok_u = runner.forward_step(
                z[0], t[None], ctx_u, active_idx=active_idx, mode=mode,
                prev_out_tokens=prev_u, kv_cache=use_kv_u,
            )
            prev_c, prev_u = tok_c, tok_u
            v_cfg = vu + 6.0 * (vc - vu)
            z = s.step(v_cfg[None], t, z, return_dict=False, generator=gen)[0]

            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1000.0)

            if record_v:
                v_tok = (tok_u + 6.0 * (tok_c - tok_u))[0].float().cpu()  # (7800, 64)
                v_history.append(v_tok)

    timing = dict(
        denoising_ms=float(sum(step_ms)),
        early_half_ms=float(sum(step_ms[: skip_start - 1])),
        late_half_ms=float(sum(step_ms[skip_start - 1 :])),
        step_ms=[float(x) for x in step_ms],
    )
    return z.float().cpu(), timing, v_history


def build_configs():
    configs = []
    for skip_ratio in (0.30, 0.50):
        for mode in ("active_only", "reuse_kv"):
            for selector in ("oracle_l2", "oracle_cos", "random"):
                configs.append((selector, mode, skip_ratio))
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--skip-start", type=int, default=10)
    parser.add_argument("--gate0-only", action="store_true")
    parser.add_argument("--warmup", action="store_true", help="Run 1 warmup pass before measuring timings")
    args = parser.parse_args()

    torch.set_num_threads(4)
    records = [
        r for r in json.loads((PROJECT / "experiment_2/dataset_manifest.json").read_text())["records"]
        if r["role"] == "historical_development"
    ]
    records = sorted(records, key=lambda r: Path(r["path"]).parent.name)
    if args.samples:
        wanted = set(args.samples)
        records = [r for r in records if Path(r["path"]).parent.name in wanted]
    else:
        records = [r for idx, r in enumerate(records) if idx % args.num_shards == args.shard_id]

    print(f"[Shard {args.shard_id}/{args.num_shards}] GPU={torch.cuda.get_device_name(0)}, samples={len(records)}", flush=True)

    pipe = WanT2V(WAN_CONFIGS["t2v-1.3B"], "/mnt/data_hdd/models/Wan2.1-T2V-1.3B", t5_cpu=False)
    runner = SparseWanRunner(pipe.model)
    evaluator = QualityEvaluator(pipe.vae)

    # Pre-encode negative prompt once
    pipe.text_encoder.model.cuda()
    u_raw = pipe.text_encoder([pipe.sample_neg_prompt], pipe.device)
    pipe.text_encoder.model.cpu()
    torch.cuda.empty_cache()

    configs = build_configs()
    warmed = False

    for r in records:
        sid = Path(r["path"]).parent.name
        out_dir = ROOT / "results/per_sample" / sid
        out_dir.mkdir(parents=True, exist_ok=True)

        # Encode prompt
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

        # Optional warmup on first sample so CUDA kernels are compiled before timing
        if args.warmup and not warmed:
            print(f"[{sid}] Running 1 warmup pass...", flush=True)
            _ = run_trajectory(runner, r["seed"], ctx_c, ctx_u, mode="full", skip_start=args.skip_start)
            warmed = True

        # 1. Full 20-step baseline (always run to obtain v_history for Oracle + fresh timing)
        print(f"[{sid}] Running full baseline...", flush=True)
        z_full, t_full, v_history = run_trajectory(
            runner, r["seed"], ctx_c, ctx_u, mode="full",
            skip_start=args.skip_start, record_v=True,
        )

        # Check against historical e2_5 final_latent if available
        hist_path = E2_5_ROOT / "results/trajectories" / sid / "final_latent.pt"
        hist_diff = None
        if hist_path.exists():
            z_hist = torch.load(hist_path, weights_only=True).float().reshape_as(z_full)
            hist_diff = dict(
                max_abs=float((z_full - z_hist).abs().max()),
                mse=float((z_full - z_hist).square().mean()),
            )

        if args.gate0_only:
            # Verify 0%-skip active_only and reuse_kv match full exactly
            all_idx = {k: torch.arange(7800, device="cuda") for k in range(args.skip_start, 21)}
            z_ao0, t_ao0, _ = run_trajectory(runner, r["seed"], ctx_c, ctx_u, mode="active_only", indices_by_step=all_idx, skip_start=args.skip_start)
            z_kv0, t_kv0, _ = run_trajectory(runner, r["seed"], ctx_c, ctx_u, mode="reuse_kv", indices_by_step=all_idx, skip_start=args.skip_start)
            gate = dict(
                sample=sid,
                gpu=torch.cuda.get_device_name(0),
                full_denoising_ms=t_full["denoising_ms"],
                full_late_half_ms=t_full["late_half_ms"],
                hist_diff=hist_diff,
                ao0_max_abs=float((z_ao0 - z_full).abs().max()),
                kv0_max_abs=float((z_kv0 - z_full).abs().max()),
            )
            print("GATE0:", json.dumps(gate, indent=2), flush=True)
            save_json(ROOT / "results/gate0_equivalence.json", gate)
            return

        ref_rgb = evaluator.decode(z_full)
        base_row = dict(
            sample=sid,
            selector="full",
            mode="full",
            skip_ratio=0.0,
            skip_start=args.skip_start,
            active_tokens=7800,
            latent_mse=0.0,
            psnr_y=float("inf"),
            psnr_rgb=float("inf"),
            ssim=1.0,
            lpips=0.0,
            dists=0.0,
            hist_diff=hist_diff,
            **t_full,
        )
        # Replace inf with 348.131 (1e-30 clamp) for valid JSON
        base_row["psnr_y"] = 10 * math.log10(255.0 ** 2 / 1e-30)
        base_row["psnr_rgb"] = base_row["psnr_y"]
        save_json(out_dir / "full.json", base_row)
        print(f"[{sid}] FULL: {t_full['denoising_ms']:.1f} ms (late k=10..20: {t_full['late_half_ms']:.1f} ms)", flush=True)

        # 2. Run all skip configurations
        for selector, mode, skip_ratio in configs:
            tag = f"{selector}__{mode}__skip{int(round(skip_ratio * 100))}"
            out_path = out_dir / f"{tag}.json"
            if out_path.exists():
                print(f"[{sid}] {tag} CACHED", flush=True)
                continue

            idx_map = compute_oracle_active_indices(v_history, args.skip_start, skip_ratio, selector)
            z_sp, t_sp, _ = run_trajectory(
                runner, r["seed"], ctx_c, ctx_u,
                mode=mode, indices_by_step=idx_map, skip_start=args.skip_start,
            )
            img_rgb = evaluator.decode(z_sp)
            metrics = evaluator.compare(ref_rgb, img_rgb)
            row = dict(
                sample=sid,
                selector=selector,
                mode=mode,
                skip_ratio=skip_ratio,
                skip_start=args.skip_start,
                active_tokens=int(round(7800 * (1.0 - skip_ratio))),
                latent_mse=float((z_sp - z_full).square().mean()),
                speedup_total=t_full["denoising_ms"] / t_sp["denoising_ms"],
                speedup_late_half=t_full["late_half_ms"] / t_sp["late_half_ms"],
                **metrics,
                **t_sp,
            )
            save_json(out_path, row)
            print(
                f"[{sid}] {tag}: PSNR-Y={metrics['psnr_y']:.2f} dB, LPIPS={metrics['lpips']:.4f}, "
                f"DISTS={metrics['dists']:.4f}, total={t_sp['denoising_ms']:.1f}ms ({row['speedup_total']:.2f}x), "
                f"late={t_sp['late_half_ms']:.1f}ms ({row['speedup_late_half']:.2f}x)",
                flush=True,
            )

        del v_history, ref_rgb
        torch.cuda.empty_cache()

    print(f"[Shard {args.shard_id}/{args.num_shards}] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
