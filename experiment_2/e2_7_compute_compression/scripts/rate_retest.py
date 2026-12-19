"""Match measured bytes to uniform 6-bit, with grouped offline VAE probes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from mixed_stream import encode
from probe_math import TOKENS, quantize, token_view

MAX_GAP = .005


def groups_for(sample):
    grid = np.arange(TOKENS).reshape(5, 30, 52)
    rng = np.random.default_rng(27140 + int(sample[-4:]))
    groups = []
    for frame in grid:
        tiles = frame.reshape(5, 6, 4, 13).transpose(0, 2, 1, 3).reshape(20, 78)
        groups.extend(tiles[np.sort(rng.choice(20, 4, replace=False))])
    return np.asarray(groups)


def make_levels(high, low):
    levels = np.ones(TOKENS, dtype=np.uint8)
    levels[high] = 2
    levels[low] = 0
    return levels


def match_rate(latent, high, low_order, budget, scratch, exhaustive=False):
    """Search on actual complete file lengths. Retain the closest strict under-budget file."""
    widths = [5, 6, 7]
    measured = {}
    best = None

    def measure(n):
        nonlocal best
        if n not in measured:
            levels = make_levels(high, low_order[:n].ravel())
            _, tally = encode(scratch, latent, levels, widths)
            measured[n] = tally["bytes"]
            if tally["bytes"] <= budget and (best is None or tally["bytes"] > best[0]):
                best = tally["bytes"], levels, n
        return measured[n]

    if exhaustive:
        for n in range(1, len(low_order)+1):
            measure(n)
    else:
        low, upper = 1, len(low_order)
        while low <= upper:
            middle = (low+upper)//2
            if measure(middle) > budget:
                low = middle+1
            else:
                upper = middle-1
        for n in range(max(1, low-8), min(len(low_order),low+8)+1):
            measure(n)
    return best, measured


def evaluate(sample, directory, source, evaluator, base, torch):
    from run_local_probes import decode_float

    latent = np.load(source/"latent.npy")
    rgb = np.load(source/"reference.npy")
    h2 = np.load(source/"H2_step19.npy")
    all_ids = np.arange(TOKENS)
    q6 = quantize(latent, all_ids, 6)
    q6_tokens = token_view(q6)
    groups = groups_for(sample)
    from probe_math import latent_view

    quantized = {bits: token_view(quantize(latent, all_ids, bits)) for bits in (5,7)}
    full_rgb = decode_float(evaluator, latent)
    ref_rgb = decode_float(evaluator, q6)
    diffs = []
    probe_path = directory/"probe.json"
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        scratch = Path(temporary)/"trial.e27"
        baseline, base_bytes = encode(directory/"uniform.e27", latent, np.zeros(TOKENS,dtype=np.uint8), [6])
        assert np.array_equal(baseline,q6)
        budget = base_bytes["bytes"]
        if probe_path.is_file():
            diffs = json.loads(probe_path.read_text())
        else:
            for group in groups:
                y, x = divmod(int(group[0]) % 1560,52)
                # A tile plus 32-pixel context, across all output frames.
                y0, y1 = max(y*16-32,0), min((y+6)*16+32,480)
                x0, x1 = max(x*16-32,0), min((x+13)*16+32,832)
                def crop(frames):
                    return frames[:,:,y0:y1,x0:x1].permute(1,0,2,3)
                with torch.no_grad():
                    original = crop(full_rgb)
                    reference = float(evaluator.lpips(original,crop(ref_rgb)).mean())
                result = dict(tokens=group.tolist(), h2=float(h2[group].mean()))
                for bits in (5,7):
                    candidate = q6_tokens.copy()
                    candidate[group] = quantized[bits][group]
                    with torch.no_grad():
                        image = crop(decode_float(evaluator,latent_view(candidate)))
                        lpips = float(evaluator.lpips(original,image).mean())
                    zeros = np.empty(0,dtype=np.int64)
                    _, tally = encode(scratch,latent,make_levels(group,zeros) if bits==7 else make_levels(zeros,group),[5,6,7])
                    result[f"lpips_delta_{bits}"] = lpips-reference
                    result[f"bytes_delta_{bits}"] = tally["bytes"]-budget
                diffs.append(result)
                print(sample,"offline_probe",len(diffs),flush=True)
            base.b.save_json(probe_path,diffs)
        del full_rgb, ref_rgb

        rng = np.random.default_rng(27150)
        offline_up = np.argsort([-r["lpips_delta_7"] / max(r["bytes_delta_7"],1) for r in diffs],kind="stable")[::-1]
        offline_down = np.argsort([r["lpips_delta_5"] / max(-r["bytes_delta_5"],1) for r in diffs],kind="stable")
        order = np.argsort(h2,kind="stable")
        group_order = np.argsort([r["h2"] for r in diffs],kind="stable")
        random_order = rng.permutation(len(groups))
        trials = [("uniform",np.zeros(TOKENS,dtype=np.uint8),[6],budget,0)]
        search = []
        for fraction in (.05,.10,.20):
            count = round(TOKENS*fraction)
            for label, ordered in (("H2",order),("reverse",order[::-1])):
                high = ordered[-count:]
                search.append((f"{label}_{count}",high,ordered[:-count,None],False))
        for count in (2,4,6):
            for label, up, down in (("blocks_offline",offline_up,offline_down),
                                    ("blocks_H2",group_order[::-1],group_order),
                                    ("blocks_random",random_order[::-1],random_order)):
                chosen = up[:count]
                search.append((f"{label}_{count}",groups[chosen].ravel(),groups[down[~np.isin(down,chosen)]],True))
        searches = {}
        for label, high, low_order, exhaustive in search:
            matched, observed = match_rate(latent,high,low_order,budget,scratch,exhaustive)
            searches[label]=dict(rate_trials=observed,high_tokens=len(high))
            if matched is not None:
                actual, levels, low_count = matched
                trials.append((label,levels,[5,6,7],actual,low_count))
        base.b.save_json(directory/"search.json",searches)

        for label, levels, widths, actual, low_count in trials:
            stream = directory/f"{label}.e27"
            expected,tally = encode(stream,latent,levels,widths)
            assert tally["bytes"] == actual <= budget
            restored = Path(temporary)/"decoded.npy"
            subprocess.run([sys.executable,str(Path(__file__).with_name("mixed_stream.py")),str(stream),str(restored)],check=True)
            decoded = np.load(restored)
            assert np.array_equal(decoded,expected)
            quality = evaluator.compare(rgb,evaluator.decode(torch.from_numpy(decoded)))
            gap = (budget-actual)/budget
            row = dict(sample=sample,label=label,target_bytes=budget,relative_gap=gap,
                       near_match=gap<=MAX_GAP,lowered_groups_or_tokens=low_count,**tally,**quality)
            base.b.save_json(directory/f"{label}.json",row)
            print(sample,label,actual,budget,quality["lpips"],flush=True)


def main():
    import torch
    import run_probes as base

    parser = argparse.ArgumentParser()
    parser.add_argument("--shard",type=int,choices=(0,1),required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = base.ROOT
    out = root/"results"/"B2"
    with (root/"development_roster.csv").open() as handle:
        samples = [r["sample"] for r in csv.DictReader(handle) if r["screen6"]=="1"][args.shard::2]
    samples = [s for s in samples if not (out/s/"DONE.json").exists()]
    if not samples:
        return
    pipeline = base.b.WanT2V(base.b.WAN_CONFIGS["t2v-1.3B"],base.CHECKPOINT,t5_cpu=False)
    evaluator = base.b.QualityEvaluator(pipeline.vae)
    for sample in samples:
        directory = out/sample
        directory.mkdir(parents=True,exist_ok=True)
        evaluate(sample,directory,root/"results"/"A1"/sample,evaluator,base,torch)
        base.b.save_json(directory/"DONE.json",dict(sample=sample))


if __name__ == "__main__":
    main()
