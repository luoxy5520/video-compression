"""Audit E2.7 byte costs and search fixed-count precision exchanges."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / "e2_7_compute_compression"
sys.path.insert(0, str(PREVIOUS / "scripts"))

from mixed_stream import decode, encode, zstd
from probe_math import TOKENS, token_view
from rate_retest import MAX_GAP, make_levels

WIDTHS = (5, 6, 7)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def samples(shard):
    with (PREVIOUS / "development_roster.csv").open() as handle:
        return [row["sample"] for row in csv.DictReader(handle) if row["screen6"] == "1"][shard::2]


def audit(latent, reconstruction, levels, widths, tally):
    x = token_view(reconstruction)
    scales = np.tile(np.abs(latent).max(axis=(1, 2, 3)), 4)
    symbols = np.empty_like(x, dtype=np.int8)
    grouped = []
    for level, width in enumerate(widths):
        selected = levels == level
        step = np.maximum(scales / ((1 << (width - 1)) - 1), 1e-12)
        symbols[selected] = np.rint(x[selected] / step).astype(np.int8)
        grouped.append(symbols[selected].tobytes())
    bits = int(np.sum(np.asarray(widths)[levels])) * x.shape[1]
    return dict(nominal_bits=bits, packed_bytes=bits // 8,
                raw_map_bytes=(TOKENS * 2 + 7) // 8 if len(widths) > 1 else 0,
                grouped_i8_zstd_payload=len(zstd(b"".join(grouped))),
                token_order_i8_zstd_payload=len(zstd(symbols.tobytes())), **tally)


def exchanges(probes, rng):
    pairs = [((high,), (low,)) for high in range(20) for low in range(20) if high != low]
    up = sorted(range(20), key=lambda i: probes[i]["lpips_delta_7"])[:8]
    down = sorted(range(20), key=lambda i: probes[i]["lpips_delta_5"])[:8]
    shortlist = {(tuple(sorted(high)), tuple(sorted(low)))
                 for high in combinations(up, 2) for low in combinations(down, 2)
                 if not set(high).intersection(low)}
    for _ in range(256):
        order = rng.choice(20, 4, replace=False).tolist()
        shortlist.add((tuple(sorted(order[:2])), tuple(sorted(order[2:]))))
    return pairs + sorted(shortlist)


def prepare(sample, output, latent, probes):
    groups = np.array([row["tokens"] for row in probes])
    empty = np.array([], dtype=int)
    rng = np.random.default_rng(2800 + int(sample[-4:]))
    with tempfile.TemporaryDirectory(dir=output) as temp:
        trial = Path(temp) / "trial.e27"
        uniform = np.zeros(TOKENS, dtype=np.uint8)
        baseline, tally = encode(output / "uniform.e27", latent, uniform, [6])
        assert np.array_equal(baseline, decode(output / "uniform.e27"))
        budget = tally["bytes"]
        audit_rows = [dict(mode="uniform", tile=-1, **audit(latent, baseline, uniform, [6], tally))]
        for index, group in enumerate(groups):
            for mode, high, low in (("down", empty, group), ("up", group, empty)):
                levels = make_levels(high, low)
                reconstructed, tally = encode(trial, latent, levels, WIDTHS)
                bit = 5 if mode == "down" else 7
                assert tally["bytes"] - budget == probes[index][f"bytes_delta_{bit}"]
                audit_rows.append(dict(mode=mode, tile=index,
                                       **audit(latent, reconstructed, levels, WIDTHS, tally)))
        write_csv(output / "byte_audit.csv", audit_rows)

        rows = []
        for high, low in exchanges(probes, rng):
            levels = make_levels(groups[list(high)].ravel(), groups[list(low)].ravel())
            _, tally = encode(trial, latent, levels, WIDTHS)
            score = sum(probes[i]["lpips_delta_7"] for i in high)
            score += sum(probes[i]["lpips_delta_5"] for i in low)
            h2 = sum(probes[i]["h2"] for i in high) - sum(probes[i]["h2"] for i in low)
            rows.append(dict(high=list(high), low=list(low), bytes=tally["bytes"],
                             score=score, h2=h2, near=0 <= budget-tally["bytes"] <= MAX_GAP*budget))

        chosen = {}
        for count in (1, 2):
            eligible = [row for row in rows if len(row["high"]) == count and row["near"]]
            if not eligible:
                continue
            for index, row in enumerate(sorted(eligible, key=lambda row: row["score"])[:6]):
                chosen[f"{count}x{count}_offline_{index+1}"] = row
            chosen[f"{count}x{count}_h2"] = max(eligible, key=lambda row: row["h2"])
            chosen[f"{count}x{count}_random"] = eligible[int(rng.integers(len(eligible)))]
            chosen[f"{count}x{count}_closest"] = max(eligible, key=lambda row: row["bytes"])
        for label, row in chosen.items():
            levels = make_levels(groups[row["high"]].ravel(), groups[row["low"]].ravel())
            stream = output / f"{label}.e27"
            expected, tally = encode(stream, latent, levels, WIDTHS)
            assert tally["bytes"] == row["bytes"]
            assert np.array_equal(expected, decode(stream))
        save(output / "search.json", dict(budget=budget, rows=rows, chosen=chosen))
    print(sample, "CPU", len(rows), "encodes,", len(chosen), "shortlisted", flush=True)


def assess(sample, output, source, evaluator, torch):
    reference = np.load(source / "reference.npy")
    records = json.loads((output / "search.json").read_text())
    chosen = records["chosen"]
    budget = records["budget"]
    rows = []
    checked = {}
    for label, item in {"uniform": {"bytes": budget}, **chosen}.items():
        key = (tuple(item.get("high", [])), tuple(item.get("low", [])))
        if key not in checked:
            stream = output / f"{label}.e27"
            with tempfile.TemporaryDirectory(dir=output) as temp:
                restored = Path(temp) / "latent.npy"
                subprocess.run([sys.executable, str(PREVIOUS / "scripts/mixed_stream.py"),
                                str(stream), str(restored)], check=True)
                latent = np.load(restored)
                assert stream.stat().st_size == item["bytes"] <= budget
                checked[key] = evaluator.compare(reference, evaluator.decode(torch.from_numpy(latent)))
        rows.append(dict(sample=sample, label=label, bytes=item["bytes"], budget=budget,
                         high=item.get("high", []), low=item.get("low", []), **checked[key]))
    baseline = rows[0]["lpips"]
    for row in rows:
        row["delta_lpips"] = row["lpips"] - baseline
    write_csv(output / "quality.csv", rows)
    print(sample, "GPU", len(checked), "distinct files evaluated", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["cpu", "gpu"])
    parser.add_argument("--shard", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    if args.phase == "gpu":
        import torch
        import run_probes as base

        torch.set_num_threads(4)
        pipeline = base.b.WanT2V(base.b.WAN_CONFIGS["t2v-1.3B"], base.CHECKPOINT, t5_cpu=False)
        evaluator = base.b.QualityEvaluator(pipeline.vae)
    for sample in samples(args.shard):
        output = ROOT / "results" / sample
        output.mkdir(parents=True, exist_ok=True)
        source = PREVIOUS / "results" / "A1" / sample
        if args.phase == "cpu":
            if (output / "search.json").exists():
                continue
            probes = json.loads((PREVIOUS / "results" / "B2" / sample / "probe.json").read_text())
            prepare(sample, output, np.load(source / "latent.npy"), probes)
        elif not (output / "quality.csv").exists():
            assess(sample, output, source, evaluator, torch)


if __name__ == "__main__":
    main()
