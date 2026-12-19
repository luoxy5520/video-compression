"""Historical-development paired compression audit."""
import csv
import json
from pathlib import Path
import sys
import subprocess
import time
import numpy as np
from audit import ROOT, SHAPE, encode, decode, step_for
from mixed_stream import encode as old_encode
from probe_math import TOKENS

OUT = ROOT / "expanded"
MODES = ["channel_i8", "delta_all", "delta_x", "delta_y", "delta_xy"]


def coded(x, peak, ratio, mode):
    step = step_for(peak, ratio)
    q = np.rint(x/step).astype(np.int16)
    assert np.max(np.abs(q)) <= 127
    transformed = q.copy()
    if mode != "channel_i8":
        transformed[:,1:] = np.diff(q, axis=1)
    if mode in ("delta_x", "delta_xy"):
        transformed[:,:,:,1:] = np.diff(transformed,axis=3)
    if mode in ("delta_y", "delta_xy"):
        transformed[:,:,1:] = np.diff(transformed,axis=2)
    # Modular byte differences have an exact inverse for all signed byte symbols.
    meta = dict(shape=SHAPE, bits=8, ratio=ratio, transform=mode)
    blob = encode(transformed.astype(np.int8), meta, peak.tobytes(), "channel_i8")[0]
    return blob, q, q*step


def restore(path):
    data = path.read_bytes()
    size = int.from_bytes(data[4:8],"little")
    meta = json.loads(data[11:11+size])
    peak = np.frombuffer(data[11+size:75+size],"<f4").reshape(-1,1,1,1)
    mode = meta["transform"]
    q = decode(path)[0].astype(np.int8)
    for axis, apply in [(2,mode in ("delta_y","delta_xy")), (3,mode in ("delta_x","delta_xy")),
                        (1,mode != "channel_i8")]:
        if apply:
            q = np.cumsum(q,axis=axis,dtype=np.int8)
    return q, q*step_for(peak,meta["ratio"])


def match(x, peak, budget, mode, center=1.):
    low, high = .245, 64.
    best = None
    for iteration in range(23):
        ratio = round(center if iteration == 0 else (low+high)/2, 7)
        blob, q, z = coded(x,peak,ratio,mode)
        if len(blob) <= budget:
            high = ratio
            mse = float(np.mean((z-x)**2))
            if best is None or mse < best[0]:
                best = (mse,ratio)
        else:
            low = ratio
    if best is None:
        raise ValueError(budget)
    return best[1]


def prepare(scene, item, x):
    peak = np.abs(x).max(axis=(1,2,3), keepdims=True).astype("<f4")
    rows = []
    def record(label, ratio, mode, target=0):
        start = time.perf_counter()
        blob,q,z = coded(x,peak,ratio,mode)
        elapsed = 1000*(time.perf_counter()-start)
        path = scene/(label+".e29")
        path.write_bytes(blob)
        start = time.perf_counter()
        q2,z2 = restore(path)
        decoded = 1000*(time.perf_counter()-start)
        np.testing.assert_array_equal(q,q2)
        np.testing.assert_array_equal(z,z2)
        rows.append(dict(label=label, mode=mode, ratio=ratio, bytes=len(blob), budget=target,
                         encode_ms=elapsed, decode_ms=decoded, mse=float(np.mean((z-x)**2))))
        return len(blob)

    fine = item["fine"]
    if fine is None:
        _, stats = old_encode(scene/"old.e27",x,np.zeros(TOKENS,dtype=np.uint8),[6])
        fine = match(x,peak,stats["bytes"],"channel_i8")
    for name, ratio in [("q6",1.),("fine",fine)]:
        budget = record(name, ratio, "channel_i8")
        for mode in MODES[1:]:
            record(name+"_"+mode,ratio,mode,budget)
        record(name+"_refined", match(x,peak,budget,"delta_all",ratio), "delta_all",budget)
    for label, target in item["targets"].items():
        record(label, match(x,peak,target["bytes"],"delta_all"), "delta_all",target["bytes"])
    subprocess.run([sys.executable,__file__,"verify",str(scene)],check=True)
    (scene/"records.json").write_text(json.dumps(rows,indent=2))


def verify(scene):
    for path in scene.glob("*.e29"):
        q,z = restore(path)
        np.save(scene/(path.stem+".npy"),z)
        assert q.shape == SHAPE


def main():
    if sys.argv[1]=="verify":
        verify(Path(sys.argv[2]))
        return
    import torch
    torch.set_num_threads(3)
    items = json.loads((ROOT/"inputs.json").read_text())[int(sys.argv[2])::2]
    if sys.argv[1]=="gpu":
        import run_probes as base
        from wan.modules.vae import WanVAE
        evaluator = base.b.QualityEvaluator(WanVAE(vae_pth=base.CHECKPOINT+"/Wan2.1_VAE.pth", device="cuda:0"))
    for item in items:
        scene = OUT/item["sample"]
        scene.mkdir(exist_ok=True,parents=True)
        x = torch.load(item["path"],map_location="cpu",weights_only=True).reshape(SHAPE).float().numpy()
        if sys.argv[1]=="cpu":
            if not (scene/"records.json").exists():
                prepare(scene,item,x)
            print(scene.name,"CPU verified",flush=True)
            continue
        if (scene/"quality.json").exists():
            continue
        reference = evaluator.decode(torch.from_numpy(x))
        rows = json.loads((scene/"records.json").read_text())
        results = {}
        for row in rows:
            label = row["label"]
            z = np.load(scene/(label+".npy"))
            np.testing.assert_array_equal(z,restore(scene/(label+".e29"))[1])
            if "_delta_" in label:
                np.testing.assert_array_equal(z,np.load(scene/(label.split("_")[0]+".npy")))
                continue
            results[label] = evaluator.compare(reference,evaluator.decode(torch.from_numpy(z)))
        temp = scene/"quality.tmp"
        temp.write_text(json.dumps(results,indent=2))
        temp.replace(scene/"quality.json")
        print(scene.name,"GPU",len(results),flush=True)


if __name__=="__main__":
    main()
