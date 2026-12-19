"""Six-scene equal-rate check using independent-process stream decode."""
import csv
import fcntl
import subprocess
import sys
import time

import numpy as np
import torch
import run_probes as base
from mixed_stream import encode
from probe_math import TOKENS, token_view, quantize


def allocation(score):
    ranked = np.argsort(score.reshape(5,1560),axis=1,kind="stable")
    groups = np.zeros((5,1560),dtype=np.uint8)
    np.put_along_axis(groups, ranked[:,390:1170], 1, axis=1)
    np.put_along_axis(groups, ranked[:,1170:], 2, axis=1)
    return groups.ravel()


def main():
    extend = "--extend" in sys.argv
    torch.set_num_threads(4)
    a1 = base.ROOT/"results/A1"
    out = base.ROOT/"results/B"
    with (base.ROOT/"development_roster.csv").open() as file:
        samples = [r["sample"] for r in csv.DictReader(file) if r["screen6"]=="1"]
    assert all((a1/s/"DONE.json").exists() for s in samples)
    marker = "EXTENDED.json" if extend else "DONE.json"
    samples = [sample for sample in samples if not (out/sample/marker).exists()]
    if not samples:
        return
    pipeline = base.b.WanT2V(base.b.WAN_CONFIGS["t2v-1.3B"],base.CHECKPOINT,t5_cpu=False)
    evaluator = base.b.QualityEvaluator(pipeline.vae)
    for sample in samples:
        source = a1/sample
        latent = np.load(source/"latent.npy")
        reference = np.load(source/"reference.npy")
        h = np.load(source/"H2_step19.npy")
        directory = out/sample
        directory.mkdir(parents=True,exist_ok=True)
        assignments = [] if extend else [("Q0",bits,None) for bits in range(2,9)]
        for bits in ((7,) if extend else (4,5,6)):
            gain = np.square(token_view(quantize(latent,np.arange(TOKENS),bits-2)-latent)).mean(axis=1)
            gain -= np.square(token_view(quantize(latent,np.arange(TOKENS),min(bits+2,8))-latent)).mean(axis=1)
            scores = dict(Q2=np.square(token_view(latent)).mean(axis=1),Q3=h,Q4=-h,Q5=gain)
            scores.update({f"Q1_{seed}":np.random.default_rng(seed).random(TOKENS)
                           for seed in (27101,27102,27103)})
            assignments.extend((label,bits,allocation(score)) for label,score in scores.items())
        for label,bits,levels in assignments:
            prefix = directory/f"{label}_{bits}"
            if prefix.with_suffix(".json").exists():
                continue
            stream = prefix.with_suffix(".e27")
            independent = prefix.with_suffix(".npy")
            start = time.perf_counter()
            expected,count = encode(stream,latent,levels if levels is not None else np.zeros(TOKENS,dtype=np.uint8),
                                    [bits] if levels is None else [bits-2,bits,min(bits+2,8)])
            encode_seconds = time.perf_counter()-start
            start = time.perf_counter()
            subprocess.run([sys.executable,str(base.ROOT/"scripts/mixed_stream.py"),str(stream),str(independent)],check=True)
            decoded = np.load(independent)
            assert np.array_equal(expected,decoded)
            independent.unlink()
            process_decode_seconds = time.perf_counter()-start
            quality = evaluator.compare(reference,evaluator.decode(torch.from_numpy(decoded)))
            row = dict(sample=sample,label=label,bits=bits,bpp=count["bytes"]*8/(832*480*17),
                       encode_seconds=encode_seconds,process_decode_seconds=process_decode_seconds,
                       **count,**quality)
            base.b.save_json(prefix.with_suffix(".json"),row)
            print(sample,label,bits,count["bytes"],quality["lpips"],flush=True)
        base.b.save_json(directory/marker,dict(count=len(assignments)))


if __name__ == "__main__":
    with (base.ROOT/"logs/B.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
