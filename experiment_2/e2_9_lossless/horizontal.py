"""Follow-up on temporal plus horizontal prediction, selected on the development data."""
from expand import ROOT, OUT, restore, coded, match, SHAPE
import numpy as np
import json
import sys
import subprocess

if sys.argv[1]=="verify":
    for path in OUT.glob("*/horizontal.e29"):
        q,z = restore(path)
        np.save(path.with_suffix(".npy"),z)
    sys.exit(0)

import torch
torch.set_num_threads(3)
if sys.argv[1]=="gpu":
    import run_probes as base
    from wan.modules.vae import WanVAE
    evaluator = base.b.QualityEvaluator(WanVAE(vae_pth=base.CHECKPOINT+"/Wan2.1_VAE.pth",device="cuda:0"))
for item in json.loads((ROOT/"inputs.json").read_text()):
    scene = OUT/item["sample"]
    x = torch.load(item["path"],map_location="cpu",weights_only=True).reshape(SHAPE).float().numpy()
    peak = np.abs(x).max(axis=(1,2,3),keepdims=True).astype("<f4")
    fine = next(r for r in json.loads((scene/"records.json").read_text()) if r["label"]=="fine")
    path = scene/"horizontal.e29"
    if sys.argv[1]=="cpu":
        ratio = match(x,peak,fine["bytes"],"delta_x",fine["ratio"])
        blob,q,z = coded(x,peak,ratio,"delta_x")
        path.write_bytes(blob)
        q2,z2 = restore(path)
        np.testing.assert_array_equal(q,q2)
        np.testing.assert_array_equal(z,z2)
        (scene/"horizontal_size.json").write_text(json.dumps(dict(ratio=ratio,bytes=len(blob),budget=fine["bytes"])))
    else:
        ref = evaluator.decode(torch.from_numpy(x))
        z = np.load(path.with_suffix(".npy"))
        np.testing.assert_array_equal(z, restore(path)[1])
        score = evaluator.compare(ref,evaluator.decode(torch.from_numpy(z)))
        (scene/"horizontal_quality.json").write_text(json.dumps(score))
    print(item["sample"],sys.argv[1],flush=True)
if sys.argv[1]=="cpu":
    subprocess.run([sys.executable,__file__,"verify"],check=True)
