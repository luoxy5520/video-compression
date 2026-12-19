"""A2 single-token paired interventions on the six frozen development scenes."""
import hashlib
import json
import time

import numpy as np
import torch

import run_probes as base
from probe_math import SHAPE, masks, quantize, token_view


@torch.no_grad()
def decode_float(evaluator, z):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return evaluator.vae.decode([torch.from_numpy(z).cuda()])[0].float().clamp(-1, 1)


def selection(score, sample):
    rng = np.random.default_rng(27110 + int(sample[-4:]))
    groups = masks(score)
    for group in ("G1", "G2", "G3", "G4", "G5"):
        locations = groups[group]
        for t in range(5):
            same_slice = locations[locations // 1560 == t]
            for idx in rng.choice(same_slice, 2, replace=False):
                yield group, int(idx)


def crop(frames, idx):
    y, x = divmod(idx % 1560, 52)
    top = min(max(16*y + 8 - 48, 0), 480-96)
    left = min(max(16*x + 8 - 48, 0), 832-96)
    return frames[:, :, top:top+96, left:left+96].permute(1,0,2,3)


@torch.no_grad()
def evaluate(runner, evaluator, context, record, out, steps, fingerprint):
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((fingerprint + base.Path(__file__).read_text()).encode()).hexdigest()
    rng = torch.Generator(device="cuda").manual_seed(record["seed"])
    z = torch.randn((1, *SHAPE), generator=rng, device="cuda")
    full, history, snapshots = base.rollout(
        runner, context, z, base.b.make_scheduler(), rng, snapshot_steps=(19,)
    )
    replay = base.branch(runner, context, 19, snapshots[19], np.array([], dtype=np.int64))
    assert np.array_equal(replay, full)
    reference = decode_float(evaluator, full)
    repeat = decode_float(evaluator, replay)
    torch.cuda.synchronize()
    noise_rmse = float((reference-repeat).square().mean().sqrt())
    del repeat
    score = np.linalg.norm(history[17]-history[16], axis=1)
    layout = list(selection(score, out.name))
    assert len({idx for _, idx in layout}) == 50
    base.b.save_json(out/"sampling.json", dict(run=digest, layout=layout, reference_repeat_rmse=noise_rmse))
    quant_rng = np.random.default_rng(27100 + int(out.name[-4:]))
    reference_tokens = token_view(full)
    for group, idx in layout:
        target = np.array([idx], dtype=np.int64)
        ref_crop = crop(reference, idx)
        for op in quant_rng.permutation(["C", "Q4", "Q6"]):
            path = out/f"{idx}_{op}.json"
            if path.is_file() and json.loads(path.read_text()).get("run") == digest:
                continue
            begin = time.perf_counter()
            if op == "C":
                trial = base.branch(runner, context, 19, snapshots[19], target)
            else:
                trial = quantize(full, target, int(op[1:]))
            value = decode_float(evaluator, trial)
            difference = value-reference
            crop_value = crop(value, idx)
            row = dict(
                run=digest, sample=out.name, group=group, token=idx, time_slice=idx//1560,
                operation=str(op), h2=float(score[idx]),
                velocity_residual=float(np.linalg.norm(history[18][idx]-history[17][idx])),
                latent_delta_l2=float(np.linalg.norm(token_view(trial)[idx]-reference_tokens[idx])),
                full_rgb_rmse=float(difference.square().mean().sqrt()),
                local_rgb_rmse=float((crop_value-ref_crop).square().mean().sqrt()),
                local_lpips=float(evaluator.lpips(ref_crop, crop_value).mean()),
                seconds=time.perf_counter()-begin,
            )
            base.b.save_json(path, row)
        print(out.name, group, idx, time.perf_counter(), flush=True)
    base.b.save_json(out/"DONE.json", dict(run=digest, count=150, steps=[19]))


if __name__ == "__main__":
    base.evaluate_sample = evaluate
    base.main()
