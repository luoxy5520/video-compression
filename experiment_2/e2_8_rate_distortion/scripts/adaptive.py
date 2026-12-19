"""Compare spatial precision allocation against the E2.8 byte-aligned baseline."""
import argparse
from itertools import product
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from residual import step_for
from run import PREVIOUS, ROOT, samples, save, write_csv
from mixed_stream import zstd
from probe_math import SHAPE, TOKENS, latent_view, token_view

MAGIC = b"E28A"
METHODS = ("h2", "reverse_h2", "random", "latent_mse")
TILES = (np.arange(TOKENS).reshape(5, 5, 6, 4, 13)
         .transpose(0, 1, 3, 2, 4).reshape(100, 78))
TILE_ID = np.argsort(TILES.ravel()) // TILES.shape[1]


def precision_map(order_high, order_low):
    high = order_high[:15]
    low = order_low[~np.isin(order_low, high)][:15]
    levels = np.ones(100, dtype=np.uint8)
    levels[high] = 0
    levels[low] = 2
    return levels


def encode_symbols(symbols, peak, ratios, levels):
    bits = (levels[:, None] >> np.arange(2)) & 1
    flags = zstd(np.packbits(bits.ravel(), bitorder="little").tobytes())
    payload = zstd(np.ascontiguousarray(latent_view(symbols)).tobytes())
    header = json.dumps({"ratios": ratios, "flags": len(flags)},
                        separators=(",", ":")).encode()
    data = MAGIC + struct.pack("<I", len(header)) + header + peak.tobytes() + flags + payload
    return data, len(flags)


def decode(path):
    data = path.read_bytes()
    assert data[:4] == MAGIC
    header_size, = struct.unpack_from("<I", data, 4)
    cursor = 8 + header_size
    header = json.loads(data[8:cursor])
    peak = np.frombuffer(data[cursor:cursor+64], dtype="<f4")
    cursor += 64
    end = cursor + header["flags"]
    raw_levels = zstd(data[cursor:end], 25)
    bits = np.unpackbits(np.frombuffer(raw_levels, dtype=np.uint8), bitorder="little").reshape(100, 2)
    levels = bits[:, 0] + 2*bits[:, 1]
    scales = np.stack([np.tile(step_for(peak, ratio), 4) for ratio in header["ratios"]])
    symbols = np.frombuffer(zstd(data[end:], int(np.prod(SHAPE))), dtype=np.int8).reshape(SHAPE)
    return latent_view(token_view(symbols)*scales[levels[TILE_ID]])


def prepare(sample, source, output, baseline, bank):
    latent = np.load(source / "latent.npy").astype(np.float32)
    x = token_view(latent)
    peak = np.abs(latent).max(axis=(1, 2, 3)).astype("<f4")
    center = bank["ratio"]
    budget = baseline.stat().st_size
    assert bank["bytes"] == budget and bank["mode"] == 0
    h2 = np.load(source / "H2_step19.npy").reshape(TOKENS)[TILES].mean(axis=1)
    rank = np.argsort(h2, kind="stable")
    random_order = np.random.default_rng(28400 + int(sample[-4:])).permutation(100)
    fixed = {"h2": precision_map(rank[::-1], rank),
             "reverse_h2": precision_map(rank, rank[::-1]),
             "random": precision_map(random_order[:15], random_order[15:])}
    rows = []
    best = {}
    for offset, spread in product(np.arange(-.075, .081, .005), (.05, .10, .20)):
        ratio = round(center + float(offset), 4)
        ratios = [round(ratio*factor, 6) for factor in (1-spread, 1, 1+spread)]
        scales = np.stack([np.tile(step_for(peak, value), 4) for value in ratios])
        quantized = np.clip(np.rint(x[None]/scales[:,None,:]), -127, 127).astype(np.int8)
        errors = (x[None] - quantized*scales[:,None,:])**2
        tile_errors = errors.mean(axis=2)[:,TILES].mean(axis=2)
        # Allocate fine steps where they save the most error. Coarsen the cheapest remaining tiles.
        high = np.argsort(tile_errors[0]-tile_errors[1], kind="stable")
        low = np.argsort(tile_errors[2]-tile_errors[1], kind="stable")
        levels_per_method = fixed | {"latent_mse": precision_map(high, low)}
        for method, levels in levels_per_method.items():
            token_levels = levels[TILE_ID]
            symbols = quantized[token_levels, np.arange(TOKENS)]
            data, map_bytes = encode_symbols(symbols, peak, ratios, levels)
            mse = float(tile_errors[levels, np.arange(100)].mean())
            near = .995*budget <= len(data) <= budget
            row = dict(method=method, bytes=len(data), map_bytes=map_bytes, ratios=ratios,
                       mse=mse, near=near)
            rows.append(row)
            if near and (method not in best or mse < best[method]["mse"]):
                path = output / f"{method}.e28a"
                path.write_bytes(data)
                np.testing.assert_array_equal(
                    decode(path), latent_view(symbols*scales[token_levels]))
                best[method] = row
    save(output / "search.json", dict(budget=budget, chosen=best, trials=rows))
    print(sample, len(rows), "encoded configurations", len(best), "matched methods", flush=True)


def assess(sample, source, output, baseline, baseline_quality, evaluator, torch):
    reference = np.load(source / "reference.npy")
    search = json.loads((output / "search.json").read_text())
    records = [dict(sample=sample, method="uniform", budget=search["budget"],
                    bytes=search["budget"], map_bytes=0, lpips=float(baseline_quality["lpips"]),
                    psnr_rgb=float(baseline_quality["psnr_rgb"]))]
    for method, item in search["chosen"].items():
        path = output / f"{method}.e28a"
        assert path.stat().st_size == item["bytes"] <= baseline.stat().st_size
        with tempfile.TemporaryDirectory(dir=output) as directory:
            restored = Path(directory) / "decoded.npy"
            subprocess.run([sys.executable, __file__, "decode", str(path), str(restored)], check=True)
            result = evaluator.compare(reference, evaluator.decode(torch.from_numpy(np.load(restored))))
        records.append(dict(sample=sample, method=method, budget=search["budget"],
                            bytes=item["bytes"], map_bytes=item["map_bytes"],
                            lpips=result["lpips"], psnr_rgb=result["psnr_rgb"]))
    for row in records:
        row["delta_lpips"] = row["lpips"]-records[0]["lpips"]
        row["delta_psnr_rgb"] = row["psnr_rgb"]-records[0]["psnr_rgb"]
    write_csv(output / "quality.tmp", records)
    (output / "quality.tmp").replace(output / "quality.csv")
    print(sample, len(records)-1, "adaptive quality records", flush=True)


def main():
    if sys.argv[1:2] == ["decode"]:
        np.save(sys.argv[3], decode(Path(sys.argv[2])))
        return
    import csv

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("cpu", "gpu"))
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if args.phase == "gpu":
        import torch
        import run_probes as base

        torch.set_num_threads(4)
        pipeline = base.b.WanT2V(base.b.WAN_CONFIGS["t2v-1.3B"], base.CHECKPOINT, t5_cpu=False)
        evaluator = base.b.QualityEvaluator(pipeline.vae)
    for sample in samples(args.shard):
        source = PREVIOUS / "results" / "A1" / sample
        output = ROOT / "results" / "stage4" / sample
        output.mkdir(parents=True, exist_ok=True)
        stage3 = ROOT / "results" / "stage3_extended" / sample
        baseline = stage3 / "base_near.e28"
        if args.phase == "cpu" and not (output / "search.json").exists():
            bank = json.loads((stage3 / "search.json").read_text())["selected"]["base_near"]
            prepare(sample, source, output, baseline, bank)
        if args.phase == "gpu" and not (output / "quality.csv").exists():
            with (stage3 / "quality.csv").open(newline="") as handle:
                quality = next(row for row in csv.DictReader(handle) if row["label"] == "base_near")
            assert int(quality["bytes"]) == baseline.stat().st_size
            assess(sample, source, output, baseline, quality, evaluator, torch)


if __name__ == "__main__":
    main()
