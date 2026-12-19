"""Execute paired E2.7 interventions with frozen E2.6 model and evaluator."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from probe_math import SHAPE, TOKENS, latent_view, masks, quantize, token_view

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT.parent/"e2_6_token_skip_oracle_probe/scripts"))
import run_oracle_probe as b

CHECKPOINT = "/mnt/data_hdd/models/Wan2.1-T2V-1.3B"


def branch_cache(cache):
    return [(k.clone(), v.clone()) for k, v in cache]


@torch.no_grad()
@torch.amp.autocast("cuda", dtype=torch.bfloat16)
def rollout(runner, context, z, scheduler, generator, start=0, snapshot_steps=(), skip=None):
    history = []
    snapshots = {}
    if skip is None:
        cond_cache, uncond_cache = [None]*30, [None]*30
        prev_cond = prev_uncond = None
    else:
        idx, old_cond, old_uncond, prev_cond, prev_uncond = skip
        cond_cache, uncond_cache = branch_cache(old_cond), branch_cache(old_uncond)
    for i in range(start, len(scheduler.timesteps)):
        t = scheduler.timesteps[i]
        if i + 1 in snapshot_steps:
            snapshots[i + 1] = (
                z.clone(), deepcopy(scheduler), generator.get_state(),
                cond_cache, uncond_cache, prev_cond, prev_uncond,
            )
        keep_cache = i + 2 in snapshot_steps
        sparse_step = skip is not None and i == start
        if keep_cache:
            cond_cache, uncond_cache = [None]*30, [None]*30
        vc, prev_cond = runner.forward_step(
            z[0], t[None], context[0], idx if sparse_step else None,
            "reuse_kv" if keep_cache or sparse_step else "full", prev_cond,
            cond_cache if keep_cache or sparse_step else None,
        )
        vu, prev_uncond = runner.forward_step(
            z[0], t[None], context[1], idx if sparse_step else None,
            "reuse_kv" if keep_cache or sparse_step else "full", prev_uncond,
            uncond_cache if keep_cache or sparse_step else None,
        )
        velocity = vu + 6 * (vc - vu)
        z = scheduler.step(velocity[None], t, z, return_dict=False, generator=generator)[0]
        if snapshot_steps:
            history.append(token_view(velocity.float().cpu().numpy()))
    return z[0].float().cpu().numpy(), history, snapshots


def branch(runner, context, k, snapshot, locations):
    latent, scheduler, rng, kc, ku, pc, pu = snapshot
    gen = torch.Generator(device="cuda")
    gen.set_state(rng)
    skip = None
    if len(locations):
        keep = np.ones(TOKENS, dtype=bool)
        keep[locations] = False
        idx = torch.from_numpy(np.flatnonzero(keep)).cuda()
        skip = (idx, kc, ku, pc, pu)
    return rollout(runner, context, latent.clone(), deepcopy(scheduler), gen, k-1, skip=skip)[0]


def save_array(path, array):
    with path.with_suffix(".tmp").open("wb") as f:
        np.save(f, array)
    path.with_suffix(".tmp").replace(path)


def evaluate_sample(runner, evaluator, context, record, out, steps, fingerprint):
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cuda").manual_seed(record["seed"])
    initial = torch.randn((1, *SHAPE), generator=gen, device="cuda")
    scheduler = b.make_scheduler()
    assert len(scheduler.timesteps) == 20
    torch.cuda.synchronize()
    started = time.perf_counter()
    latent, history, snapshots = rollout(runner, context, initial, scheduler, gen, snapshot_steps=steps)
    reference = evaluator.decode(torch.from_numpy(latent))
    reference_seconds = time.perf_counter()-started
    assert np.array_equal(latent, latent_view(token_view(latent)))
    patched = torch.from_numpy(token_view(latent))[None].cuda()
    assert np.array_equal(latent, runner.model.unpatchify(patched, runner.grid_sizes)[0].cpu().numpy())
    empty = np.empty(0, dtype=np.int64)
    assert np.array_equal(latent, quantize(latent, empty, 4))
    initial_rng = torch.Generator(device="cuda").manual_seed(record["seed"])
    torch.randn((1, *SHAPE), generator=initial_rng, device="cuda")
    full, _, _ = rollout(runner, context, initial.clone(), b.make_scheduler(), initial_rng)
    replay_differences = {}
    for k in steps:
        replay = branch(runner, context, k, snapshots[k], empty)
        replay_differences[str(k)] = float(np.max(np.abs(replay - latent)))
    gate = dict(
        run=fingerprint, sample=out.name, seed=record["seed"],
        reference_seconds=reference_seconds,
        full_max_abs=float(np.max(np.abs(full - latent))), replay_max_abs=replay_differences,
        timesteps=scheduler.timesteps.cpu().tolist(), sigmas=scheduler.sigmas.cpu().tolist(),
        cuda_device=os.getenv("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
        latent_sha256=hashlib.sha256(latent.tobytes()).hexdigest(),
    )
    b.save_json(out/"gate.json", gate)
    assert gate["full_max_abs"] == 0 and all(x == 0 for x in replay_differences.values()), gate
    save_array(out/"latent.npy", latent)
    save_array(out/"reference.npy", reference)
    order_rng = np.random.default_rng(27100)
    for k in steps:
        score = np.linalg.norm(history[k-2]-history[k-3], axis=1)
        save_array(out/f"H2_step{k}.npy", score)
        groups = masks(score)
        if k != 19:
            groups = {key:groups[key] for key in ("G1","G5")}
        cases = [(g, op) for g in groups for op in ("C", "Q4", "Q6")]
        for case_index in order_rng.permutation(len(cases)):
            group, op = cases[case_index]
            locations = groups[group]
            path = out/f"step{k}_{group}_{op}.json"
            location_digest = hashlib.sha256(locations.astype("<i8").tobytes()).hexdigest()
            if path.exists():
                row = json.loads(path.read_text())
                if (row["run"], row["mask_sha256"], row["latent_sha256"]) == (
                    fingerprint, location_digest, gate["latent_sha256"]
                ):
                    continue
            started = time.perf_counter()
            if op == "C":
                candidate = branch(runner, context, k, snapshots[k], locations)
            else:
                candidate = quantize(latent, locations, int(op[1:]))
                untouched = np.ones(TOKENS, dtype=bool)
                untouched[locations] = False
                assert np.array_equal(token_view(latent)[untouched], token_view(candidate)[untouched])
            rgb = evaluator.decode(torch.from_numpy(candidate))
            seconds = time.perf_counter()-started
            assert np.isfinite(candidate).all()
            quality = evaluator.compare(reference, rgb)
            row = dict(
                run=fingerprint, sample=out.name, step=k, group=group, operation=op,
                mask_sha256=location_digest, latent_sha256=gate["latent_sha256"],
                count=len(locations), score=float(score[locations].mean()),
                latent_mse=float(np.mean((candidate-latent)**2)), seconds=seconds, **quality,
            )
            b.save_json(path, row)
            print(out.name, k, group, op, quality["lpips"], flush=True)
    b.save_json(out/"DONE.json", dict(run=fingerprint, steps=steps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["smoke","screen6","development18"], default="smoke")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"A1")
    parser.add_argument("--extra-steps", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with (ROOT/"development_roster.csv").open() as f:
        selected = [r for r in csv.DictReader(f) if r[args.split] == "1"]
    manifest = json.loads((ROOT.parent/"dataset_manifest.json").read_text())["records"]
    records = {Path(r["path"]).parent.name:r for r in manifest if r["role"]=="historical_development"}
    assert all(records[r["sample"]]["seed"] == int(r["seed"]) for r in selected)
    steps = (10,16,19,20) if args.extra_steps else (19,)
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes() + (ROOT/"scripts/probe_math.py").read_bytes()
        + Path(b.__file__).read_bytes() + repr(steps).encode()
    ).hexdigest()
    print("loading Wan and evaluator", flush=True)
    pipe = b.WanT2V(b.WAN_CONFIGS["t2v-1.3B"], CHECKPOINT, t5_cpu=False)
    runner = b.SparseWanRunner(pipe.model)
    evaluator = b.QualityEvaluator(pipe.vae)
    pipe.text_encoder.model.cuda()
    negative = pipe.text_encoder([pipe.sample_neg_prompt],pipe.device)
    pipe.text_encoder.model.cpu()
    for row in selected:
        out = args.output/row["sample"]
        if (out/"DONE.json").is_file() and json.loads((out/"DONE.json").read_text())["run"] == fingerprint:
            continue
        record = records[row["sample"]]
        pipe.model.cpu()
        torch.cuda.empty_cache()
        pipe.text_encoder.model.cuda()
        positive = pipe.text_encoder([record["prompt"]],pipe.device)
        pipe.text_encoder.model.cpu()
        torch.cuda.empty_cache()
        pipe.model.cuda()
        with torch.no_grad(), torch.amp.autocast("cuda",dtype=torch.bfloat16):
            context = runner.encode_context(positive), runner.encode_context(negative)
        evaluate_sample(runner, evaluator, context, record, out, steps, fingerprint)


if __name__ == "__main__":
    main()
