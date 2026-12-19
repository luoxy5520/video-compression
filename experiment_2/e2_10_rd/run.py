"""E2.10 paired budget tests on the historical development roster."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "e2_9_lossless"
sys.path.insert(0, str(PREV))
from expand import SHAPE, coded, match, restore, step_for
from audit import encode

from run_budgets import BUDGETS
METHODS = ("channel_i8", "delta_all", "delta_x")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def fixed_probe(x, peak, ratio):
    sizes = {}
    for mode in (*METHODS, "delta_y", "delta_xy"):
        blob, q, _ = coded(x, peak, ratio, mode)
        sizes[mode] = len(blob)
    # Isolate spatial correlation at identical quantized symbols.
    diff = q.copy()
    diff[:,:,:,1:] = np.diff(q, axis=3)
    meta = dict(shape=SHAPE, bits=8, ratio=ratio, transform="space_x")
    blob = encode(diff.astype(np.int8), meta, peak.tobytes(), "channel_i8")[0]
    from mixed_stream import zstd
    start = 11 + int.from_bytes(blob[4:8], "little") + 64
    raw = np.frombuffer(zstd(blob[start:], q.size), np.int8).reshape(SHAPE)
    np.testing.assert_array_equal(np.cumsum(raw, axis=3, dtype=np.int8), q)
    sizes["space_x"] = len(blob)
    return sizes


def prepare(scene, x, item):
    peak = np.abs(x).max(axis=(1,2,3),keepdims=True).astype("<f4")
    targets = [(f"{method}_{budget}",method,budget) for method in METHODS for budget in BUDGETS]
    targets.extend((key, "delta_x", t["bytes"]) for key,t in item["targets"].items())
    rows = []
    for label,method,budget in targets:
        start = time.perf_counter()
        ratio = match(x,peak,budget,method)
        blob,q,z = coded(x,peak,ratio,method)
        elapsed = 1000*(time.perf_counter()-start)
        path = scene/(label+".e29")
        path.write_bytes(blob)
        assert path.stat().st_size <= budget
        q2,z2 = restore(path)
        np.testing.assert_array_equal(q2,q)
        np.testing.assert_array_equal(z2,z)
        rows.append(dict(label=label,method=method,ratio=ratio,budget=budget,
                         bytes=len(blob),near=len(blob)>=.995*budget,search_ms=elapsed))
    subprocess.run([sys.executable, str(PREV/"expand.py"), "verify", str(scene)],check=True)
    for row in rows:
        z = np.load(scene/(row["label"]+".npy"))
        step = step_for(peak,row["ratio"])
        np.testing.assert_array_equal(z, np.rint(x/step)*step)
    probes = {str(ratio):fixed_probe(x,peak,ratio) for ratio in (0.65,1.,2.,4.,8.)}
    save(scene/"rates.json",dict(rows=rows,probes=probes))
    print(scene.name, "verified", len(rows), sum(r["near"] for r in rows),flush=True)


def main():
    import torch
    torch.set_num_threads(3)
    items = json.loads((PREV/"inputs.json").read_text())[int(sys.argv[2])::2]
    if sys.argv[1]=="gpu":
        import run_probes as base
        from wan.modules.vae import WanVAE
        evaluator = base.b.QualityEvaluator(WanVAE(vae_pth=base.CHECKPOINT+"/Wan2.1_VAE.pth",device="cuda:0"))
    for item in items:
        scene = ROOT/"results"/item["sample"]
        scene.mkdir(exist_ok=True,parents=True)
        x = torch.load(item["path"],map_location="cpu",weights_only=True).reshape(SHAPE).float().numpy()
        if sys.argv[1]=="cpu":
            if not (scene/"rates.json").exists():
                prepare(scene,x,item)
            continue
        reference = evaluator.decode(torch.from_numpy(x))
        path = scene/"quality.json"
        scores = json.loads(path.read_text()) if path.exists() else {}
        for row in json.loads((scene/"rates.json").read_text())["rows"]:
            label = row["label"]
            if label not in scores:
                latent = np.load(scene/(label+".npy"))
                scores[label] = evaluator.compare(reference,evaluator.decode(torch.from_numpy(latent)))
                save(path,scores)
        print(scene.name,"quality",len(scores),flush=True)


if __name__=="__main__":
    main()
