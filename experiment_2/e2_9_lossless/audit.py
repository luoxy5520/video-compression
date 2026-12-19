"""Matched lossless coding of the exact E2.8 integer arrays."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "e2_8_rate_distortion"
sys.path.insert(0, str(OLD / "scripts"))
from residual import decode as old_decode, step_for
from mixed_stream import pack, unpack, zstd
from probe_math import SHAPE, latent_view, token_view

MODES = ("token_pack", "channel_pack", "token_offset", "channel_offset",
         "token_i8", "channel_i8", "channel_zigzag", "delta_all", "delta_late",
         "delta_selected", "delta16")


def predict(q, start):
    out = q.copy()
    out[:, start:] = q[:, start:] - q[:, start-1:-1]
    return out


def encode(q, meta, peak, mode):
    bits = meta["bits"]
    offset = 1 << (bits-1)
    symbols = token_view(q) if mode.startswith("token") else q
    flags = 0
    if mode.endswith("_pack"):
        raw = pack(symbols, bits)
    elif mode.endswith("_offset"):
        raw = (symbols+offset).astype(np.uint8).tobytes()
    elif mode == "channel_zigzag":
        raw = (2*np.abs(q)-(q<0)).astype(np.uint8).tobytes()
    else:
        if mode.startswith("delta"):
            diff = predict(q, 2 if mode == "delta_late" else 1)
            if mode == "delta_selected":
                symbols = q.copy()
                for c in range(len(q)):
                    a = zstd(q[c].astype(np.int8).tobytes())
                    b = zstd(diff[c].astype(np.int8).tobytes())
                    if len(b) < len(a):
                        flags |= 1 << c
                        symbols[c] = diff[c]
            else:
                symbols = diff
        assert symbols.min() >= -128 and symbols.max() <= 127
        raw = symbols.astype("<i2" if mode == "delta16" else np.int8).tobytes()
    payload = zstd(raw)
    header = json.dumps(meta, separators=(",", ":")).encode()
    prefix = struct.pack("<4sIBH", b"E29A", len(header), MODES.index(mode), flags)
    return prefix + header + peak + payload, len(payload), flags


def decode(path):
    data = path.read_bytes()
    magic, length, index, flags = struct.unpack_from("<4sIBH", data)
    assert magic == b"E29A"
    meta = json.loads(data[11:11+length])
    mode = MODES[index]
    cursor = 11+length
    peak = np.frombuffer(data[cursor:cursor+64], dtype="<f4").reshape(-1,1,1,1)
    n = int(np.prod(meta["shape"]))
    bits = meta["bits"]
    raw = zstd(data[cursor+64:], n*bits//8 if mode.endswith("_pack") else n*(2 if mode == "delta16" else 1))
    if mode.endswith("_pack"):
        q = unpack(raw, bits, n)
    elif mode.endswith("_offset"):
        q = np.frombuffer(raw, np.uint8).astype(np.int16) - (1 << (bits-1))
    elif mode == "channel_zigzag":
        zig = np.frombuffer(raw, np.uint8).astype(np.int16)
        q = (zig >> 1) ^ -(zig & 1)
    else:
        q = np.frombuffer(raw, "<i2" if mode == "delta16" else np.int8).astype(np.int16)
    q = latent_view(q.reshape(-1, 64)) if mode.startswith("token") else q.reshape(meta["shape"])
    if mode.startswith("delta"):
        start = 2 if mode == "delta_late" else 1
        for c in range(len(q)):
            if mode != "delta_selected" or flags & (1 << c):
                for t in range(start, q.shape[1]):
                    q[c,t] += q[c,t-1]
    return q, q*step_for(peak,meta["ratio"])


def source(path):
    data = path.read_bytes()
    length, = struct.unpack_from("<I", data, 4)
    header = json.loads(data[8:8+length])
    assert data[:4] == b"E28R" and header["mode"] == 0 and header["count"] == 0
    cursor = 8+length
    peak = data[cursor:cursor+64]
    q = np.frombuffer(zstd(data[cursor+64:], int(np.prod(SHAPE))), np.int8).reshape(SHAPE)
    bits = int(np.abs(q).max()).bit_length()+1
    assert bits <= 7
    return q.astype(np.int16), dict(shape=SHAPE, ratio=header["ratio"], bits=bits), peak, header["base"]


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    paths = sorted((OLD / "results/stage3_extended").glob("sample_*"))
    assert len(paths) == 6
    rows = []
    for scene in paths:
        for label in ("same_q6_symbols", "base_near", "q4"):
            path = scene / (("same_q6_symbols" if label == "q4" else label)+".e28")
            q, meta, peak, original_payload = source(path)
            expected = old_decode(path)
            if label == "q4":
                original = np.load(OLD.parent/"e2_7_compute_compression"/"results"/"A1"/scene.name/"latent.npy")
                peak_arr = np.frombuffer(peak, "<f4").reshape(-1,1,1,1)
                meta.update(bits=4, ratio=31/7)
                step = step_for(peak_arr, meta["ratio"])
                q = np.clip(np.rint(original/step), -7, 7).astype(np.int16)
                expected = q*step
            for mode in MODES:
                data, payload, flags = encode(q, meta, peak, mode)
                if mode == "channel_i8" and label != "q4":
                    assert payload == original_payload
                with tempfile.TemporaryDirectory(dir=out) as directory:
                    stream = Path(directory)/"sample.e29"
                    stream.write_bytes(data)
                    restored = Path(directory)/"out.npz"
                    subprocess.run([sys.executable, __file__, "decode", str(stream), str(restored)], check=True)
                    with np.load(restored) as decoded:
                        np.testing.assert_array_equal(decoded["q"], q)
                        np.testing.assert_array_equal(decoded["latent"], expected)
                    rows.append(dict(sample=scene.name, label=label, mode=mode, bits=meta["bits"],
                                     original=path.stat().st_size if label != "q4" else "", bytes=stream.stat().st_size,
                                     payload=payload, flags=flags, verified=True))
            print(scene.name, label, "verified", flush=True)
    with (out/"metrics.csv").open("w",newline="") as handle:
        writer = csv.DictWriter(handle,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1:2] == ["decode"]:
        q, latent = decode(Path(sys.argv[2]))
        np.savez(sys.argv[3], q=q, latent=latent)
    else:
        main()
