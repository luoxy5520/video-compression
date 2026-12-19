"""E2.8 Stage 3. Encode a scalar base and optional half-step corrections."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from run import PREVIOUS, ROOT, samples, save, write_csv
from mixed_stream import decode as decode_e27, pack, unpack, zstd

MAGIC = b"E28R"


def step_for(peak, ratio):
    return np.maximum(peak / np.float32(31) * np.float32(ratio), np.float32(1e-12))


def make_base(latent, peak, ratio):
    step = step_for(peak, ratio)
    q = np.clip(np.rint(latent / step), -127, 127).astype(np.int8)
    recon = q * step
    max_abs = int(np.abs(q).max())
    bits = max(2, max_abs.bit_length() + 1)
    packed = zstd(pack(q, bits))
    symbols = zstd(q.tobytes())
    mode, payload = (bits, packed) if len(packed) <= len(symbols) else (0, symbols)
    return step, recon, mode, payload


def serialize(shape, peak, ratio, mode, payload, selected, signs):
    if selected.any():
        mask = zstd(np.packbits(selected, bitorder="little").tobytes())
        sign = zstd(np.packbits(signs[selected], bitorder="little").tobytes())
    else:
        mask = sign = b""
    header = json.dumps(dict(shape=shape, ratio=ratio, mode=mode, base=len(payload),
                             mask=len(mask), sign=len(sign), count=int(selected.sum())),
                        separators=(",", ":")).encode()
    stream = MAGIC + struct.pack("<I", len(header)) + header + peak.tobytes() + payload + mask + sign
    return stream, dict(bytes=len(stream), base_bytes=len(payload), mask_bytes=len(mask),
                        sign_bytes=len(sign), corrected=int(selected.sum()), ratio=ratio, mode=mode)


def decode(path):
    data = path.read_bytes()
    assert data[:4] == MAGIC
    header_size, = struct.unpack_from("<I", data, 4)
    offset = 8 + header_size
    header = json.loads(data[8:offset])
    shape = tuple(header["shape"])
    n = int(np.prod(shape))
    peak = np.frombuffer(data[offset:offset+4*shape[0]], dtype="<f4").reshape(-1, 1, 1, 1)
    offset += peak.nbytes
    base_end = offset + header["base"]
    mode = header["mode"]
    size = (n*mode+7)//8 if mode else n
    raw = zstd(data[offset:base_end], size)
    q = unpack(raw, mode, n) if mode else np.frombuffer(raw, dtype=np.int8)
    step = step_for(peak, header["ratio"])
    reconstructed = q.reshape(shape) * step
    count = header["count"]
    mask_end = base_end + header["mask"]
    assert len(data) == mask_end + header["sign"]
    if count:
        selected = np.unpackbits(
            np.frombuffer(zstd(data[base_end:mask_end], (n+7)//8), dtype=np.uint8),
            count=n, bitorder="little"
        ).astype(bool)
        assert count == selected.sum()
        signs = np.unpackbits(
            np.frombuffer(zstd(data[mask_end:], (count+7)//8), dtype=np.uint8),
            count=count, bitorder="little"
        )
        reconstructed.ravel()[selected] += (
            np.broadcast_to(step, shape).ravel()[selected] * (signs.astype(np.float32)-0.5)
        )
    return reconstructed


def prepare(sample, source, output, baseline, previous=None):
    latent = np.load(source / "latent.npy").astype(np.float32)
    peak = np.abs(latent).max(axis=(1, 2, 3), keepdims=True).astype("<f4")
    budget = baseline.stat().st_size
    trials = []
    best = {}
    zero = np.zeros(latent.size, dtype=bool)

    def retain(label, stream, row, expected):
        if label not in best or row["mse"] < best[label]["mse"]:
            path = output / f"{label}.e28"
            path.write_bytes(stream)
            np.testing.assert_array_equal(decode(path), expected)
            best[label] = row.copy()

    if previous is None:
        ratios = sorted(set(np.round(np.linspace(.75, 1.65, 46), 3).tolist()+[1.0]))
    else:
        import shutil

        earlier = json.loads((previous / "search.json").read_text())
        assert earlier["budget"] == budget
        trials = earlier["trials"]
        best = earlier["selected"]
        for label in best:
            shutil.copyfile(previous / f"{label}.e28", output / f"{label}.e28")
        ratios = np.round(np.arange(.40, .75, .005), 3).tolist()
    for ratio in ratios:
        step, reconstructed, mode, payload = make_base(latent, peak, ratio)
        error = (latent-reconstructed).ravel()
        signs = error > 0
        half = np.broadcast_to(step, latent.shape).ravel() * np.float32(.5)
        gain = 2*np.abs(error)*half-half**2
        order = np.argsort(-gain, kind="stable")
        positive = int(np.count_nonzero(gain > 0))
        base_mse = float(np.mean(error**2, dtype=np.float64))
        counts = [0, *sorted({int(round(latent.size*f)) for f in
                              (.0005,.001,.002,.004,.008,.012,.016,.024,.032,.05,.07,.10,.15,.20)})]
        base_stream, base_row = serialize(latent.shape, peak, ratio, mode, payload, zero, signs)
        for count in counts:
            if count > positive:
                continue
            if count:
                selected = zero.copy()
                selected[order[:count]] = True
                stream, row = serialize(latent.shape, peak, ratio, mode, payload, selected, signs)
            else:
                selected = zero
                stream, row = base_stream, base_row.copy()
            row["mse"] = base_mse - float(np.sum(gain[order[:count]], dtype=np.float64))/latent.size
            trials.append(row)
            if ratio == 1 and count == 0:
                np.testing.assert_array_equal(reconstructed, decode_e27(baseline))
                retain("same_q6_symbols", stream, row, reconstructed)
            if row["bytes"] > budget:
                continue
            if count:
                if "residual" not in best or row["mse"] < best["residual"]["mse"]:
                    enhanced = reconstructed.copy()
                    enhanced.ravel()[selected] += half[selected]*(2*signs[selected]-1)
                    retain("residual", stream, row, enhanced)
                    base_record = base_row | {"mse": base_mse}
                    (output / "residual_base.e28").write_bytes(base_stream)
                    np.testing.assert_array_equal(decode(output / "residual_base.e28"), reconstructed)
                    best["residual_base"] = base_record
                if row["bytes"] >= .995*budget and (
                    "residual_near" not in best or row["mse"] < best["residual_near"]["mse"]
                ):
                    enhanced = reconstructed.copy()
                    enhanced.ravel()[selected] += half[selected]*(2*signs[selected]-1)
                    retain("residual_near", stream, row, enhanced)
            else:
                retain("base_only", stream, row, reconstructed)
                if row["bytes"] >= .995*budget:
                    retain("base_near", stream, row, reconstructed)

    save(output / "search.json", dict(budget=budget, selected=best, trials=trials))
    print(sample, len(trials), "encoded candidates", flush=True)


def measure(sample, source, output, baseline, evaluator, torch):
    reference = np.load(source / "reference.npy")
    search = json.loads((output / "search.json").read_text())
    budget = search["budget"]
    reference_latent = decode_e27(baseline)
    scores = evaluator.compare(reference, evaluator.decode(torch.from_numpy(reference_latent)))
    rows = [dict(sample=sample, label="uniform", budget=budget, bytes=budget, base_bytes="",
                 mask_bytes=0, sign_bytes=0, corrected=0, ratio=1, mode="", mse="", **scores)]
    for label, row in search["selected"].items():
        path = output / f"{label}.e28"
        assert path.stat().st_size == row["bytes"]
        with tempfile.TemporaryDirectory(dir=output) as directory:
            restored = Path(directory) / "restored.npy"
            subprocess.run([sys.executable, __file__, "decode", str(path), str(restored)], check=True)
            latent = np.load(restored)
        quality = scores if np.array_equal(latent, reference_latent) else evaluator.compare(
            reference, evaluator.decode(torch.from_numpy(latent))
        )
        rows.append(dict(sample=sample, label=label, budget=budget, **row, **quality))
    for row in rows:
        row["delta_lpips"] = row["lpips"] - scores["lpips"]
    temp = output / "quality.tmp"
    write_csv(temp, rows)
    temp.replace(output / "quality.csv")
    print(sample, len(rows), "decoded quality records", flush=True)


def main():
    if sys.argv[1:2] == ["decode"]:
        np.save(sys.argv[3], decode(Path(sys.argv[2])))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["cpu", "gpu"])
    parser.add_argument("--shard", required=True, type=int, choices=[0, 1])
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    if args.phase == "gpu":
        import torch
        import run_probes as base

        torch.set_num_threads(4)
        pipeline = base.b.WanT2V(base.b.WAN_CONFIGS["t2v-1.3B"], base.CHECKPOINT, t5_cpu=False)
        evaluator = base.b.QualityEvaluator(pipeline.vae)
    for sample in samples(args.shard):
        previous = ROOT / "results" / "stage3" / sample
        output = previous.parent.with_name("stage3_extended") / sample if args.extend else previous
        output.mkdir(parents=True, exist_ok=True)
        source = PREVIOUS / "results" / "A1" / sample
        baseline = ROOT / "results" / sample / "uniform.e27"
        if args.phase == "cpu" and not (output / "search.json").exists():
            prepare(sample, source, output, baseline, previous if args.extend else None)
        if args.phase == "gpu" and not (output / "quality.csv").exists():
            measure(sample, source, output, baseline, evaluator, torch)


if __name__ == "__main__":
    main()
