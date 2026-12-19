"""E2.11: same-video complete-stream rate matching with channel rANS."""
from pathlib import Path
import json
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"e2_10_rd"))
from entropy import BUDGETS, SHAPE, MODES, transform, compress, decode
from expand import step_for
from mixed_stream import zstd


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def quantize(x, peak, ratio):
    step = step_for(peak,ratio)
    q = np.rint(x/step)
    assert np.max(np.abs(q))<=127
    return q.astype(np.int8)


def estimate(symbols):
    vals = symbols.view(np.uint8).reshape(16,-1)
    counts = np.stack([np.bincount(v,minlength=256) for v in vals])
    freq = counts*(65536-257)//vals.shape[1]+1
    freq[np.arange(16),counts.argmax(axis=1)] += 65535-freq.sum(axis=1)
    side = len(zstd(freq.astype("<u2").tobytes()))
    return 90+side+float((counts*(16-np.log2(freq))).sum())/8


def candidate(x, peak, ratio, modes, exact):
    q = quantize(x,peak,ratio)
    best = None
    for mode in modes:
        symbols = transform(q,mode)
        if exact:
            payload,side = compress(symbols)
            data = struct.pack("<4sBBd",b"E210",MODES.index(mode),1,ratio)+peak.tobytes()+payload
            record = len(data), mode, data, side
        else:
            record = estimate(symbols), mode, None, None
        if best is None or record[0]<best[0]:
            best = record
    return best


def search(x, peak, budget):
    low,high = .245,64.
    _,mode,_,_ = candidate(x,peak,1.,MODES,False)
    for i in range(17):
        ratio = (low*high)**.5
        modes = MODES if i in (2,6,11,16) else (mode,)
        size,mode,_,_ = candidate(x,peak,ratio,modes,False)
        if size<=budget:
            high=ratio
        else:
            low=ratio
    best=None
    ratio=high
    for i in range(10):
        size,mode,data,side = candidate(x,peak,ratio,MODES if i==0 else (mode,),True)
        if size<=budget:
            if best is None or ratio<best[0]:
                best=(ratio,mode,data,side)
            if size>=.999*budget or ratio<=.245001:
                break
            high=ratio
            ratio=max(.245, ratio*(1-min(.12,(budget-size)/max(size,1)*.6))) if i==0 else (low+high)/2
        else:
            low=ratio
            if best is None:
                high=min(64.,ratio*(1.0002+min(.20,(size-budget)/budget)))
            ratio=high if best is None else (low+high)/2
    if best is None:
        raise ValueError(f"no feasible configuration for {budget}")
    return best


def load(item):
    import torch
    return torch.load(item["path"],weights_only=True,map_location="cpu").float().reshape(SHAPE).numpy()


def prepare(item):
    scene=ROOT/"results"/item["sample"]
    scene.mkdir(parents=True,exist_ok=True)
    if (scene/"rates.json").exists():
        return
    x=load(item)
    peak=np.abs(x).max(axis=(1,2,3),keepdims=True).astype("<f4")
    targets={str(b):b for b in BUDGETS}
    targets.update({k:v["bytes"] for k,v in item["targets"].items()})
    rows=[]
    for label,budget in targets.items():
        start=time.perf_counter()
        ratio,mode,data,side=search(x,peak,budget)
        elapsed=time.perf_counter()-start
        path=scene/(label+".bin")
        path.write_bytes(data)
        assert path.stat().st_size==len(data)<=budget
        rows.append(dict(label=label,bytes=len(data),budget=budget,near=len(data)>=.995*budget,
                         mode=mode,ratio=ratio,side=side,search_ms=elapsed*1000))
    save(scene/"pending.json",rows)
    print(item["sample"],"encoded",sum(r["near"] for r in rows),flush=True)


def verify(item):
    scene=ROOT/"results"/item["sample"]
    if (scene/"rates.json").exists():
        return
    x=load(item)
    peak=np.abs(x).max(axis=(1,2,3),keepdims=True).astype("<f4")
    rows=json.loads((scene/"pending.json").read_text())
    for r in rows:
        start=time.perf_counter()
        q,z=decode(scene/(r["label"]+".bin"))
        r["decode_ms"]=1000*(time.perf_counter()-start)
        expected=quantize(x,peak,r["ratio"])
        np.testing.assert_array_equal(q,expected)
        np.testing.assert_array_equal(z,expected*step_for(peak,r["ratio"]))
        np.save(scene/(r["label"]+".npy"),z)
    save(scene/"rates.json",rows)
    print(item["sample"],"verified",len(rows),flush=True)


def main():
    import torch
    torch.set_num_threads(2)
    items=json.loads((ROOT/"inputs.json").read_text())[int(sys.argv[2])::2]
    if sys.argv[1]=="cpu":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(prepare,items))
        subprocess.run([sys.executable,__file__,"verify",sys.argv[2]],check=True)
        return
    if sys.argv[1]=="verify":
        for item in items:
            verify(item)
        return
    import run_probes as base
    from wan.modules.vae import WanVAE
    evaluator=base.b.QualityEvaluator(WanVAE(vae_pth=base.CHECKPOINT+"/Wan2.1_VAE.pth",device="cuda:0"))
    for item in items:
        scene=ROOT/"results"/item["sample"]
        path=scene/"quality.json"
        scores=json.loads(path.read_text()) if path.exists() else {}
        ref=evaluator.decode(torch.from_numpy(load(item)))
        for row in json.loads((scene/"rates.json").read_text()):
            label=row["label"]
            if label not in scores:
                z=np.load(scene/(label+".npy"))
                scores[label]=evaluator.compare(ref,evaluator.decode(torch.from_numpy(z)))
                save(path,scores)
        print(scene.name,"quality",len(scores),flush=True)


if __name__=="__main__":
    main()
