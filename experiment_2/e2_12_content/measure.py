"""Extract features from uncompressed references and audit historical H.264 comparisons."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
E2 = ROOT.parent
sys.path.insert(0,str(E2/"e2_11_rans"))
from evaluate import load, save
import run_probes as base
from wan.modules.vae import WanVAE


def correlation(x,axis):
    a=np.take(x,range(x.shape[axis]-1),axis=axis).ravel()
    b=np.take(x,range(1,x.shape[axis]),axis=axis).ravel()
    return float(np.corrcoef(a,b)[0,1])


def features(x,y):
    dt=np.diff(y,axis=0)
    return dict(frame_change=float(np.abs(dt).mean()),
                texture=float((np.abs(np.diff(y,axis=1)).mean()+np.abs(np.diff(y,axis=2)).mean())/2),
                latent_t=correlation(x,1),latent_y=correlation(x,2),latent_x=correlation(x,3),
                latent_dt=float(np.abs(np.diff(x,axis=1)).mean()),
                latent_dx=float(np.abs(np.diff(x,axis=3)).mean()))


def h264(path,ref,y,evaluator):
    raw=subprocess.run(["ffmpeg","-v","error","-threads","4","-i",str(path),"-f","rawvideo",
                        "-pix_fmt","yuv420p","pipe:1"],capture_output=True,check=True).stdout
    yy=np.frombuffer(raw,np.uint8).reshape(17,-1)[:,:480*832].reshape(y.shape)
    score=float(10*np.log10(255**2/np.mean((yy-y)**2)))
    rgb=subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","yuv420p","-s","832x480",
                        "-r","16","-i","pipe:0","-vf","scale=in_range=limited:out_range=full:in_color_matrix=bt709",
                        "-f","rawvideo","-pix_fmt","rgb24","pipe:1"],input=raw,capture_output=True,check=True).stdout
    decoded=np.frombuffer(rgb,np.uint8).reshape(ref.shape).copy()
    quality=evaluator.compare(ref,decoded)
    return dict(y_native=score,lpips=quality["lpips"],dists=quality["dists"],psnr_rgb=quality["psnr_rgb"])


def main():
    torch.set_num_threads(3)
    pool=E2/"training_diagnosis/results/development_pool"
    rows=json.loads((pool/"rows.json").read_text())
    items=json.loads((E2/"e2_11_rans/inputs.json").read_text())
    evaluator=base.b.QualityEvaluator(WanVAE(vae_pth=base.CHECKPOINT+"/Wan2.1_VAE.pth",device="cuda:0"))
    for item in items[int(sys.argv[1])::2]:
        name=item["sample"]
        target=ROOT/"results"/(name+".json")
        if target.exists():
            continue
        x=load(item)
        ref=evaluator.decode(torch.from_numpy(x))
        y=evaluator.to_yuv_y(ref).reshape(17,480,832)
        result=dict(features=features(x,y),h264={})
        for r in rows:
            if r["video"]!=item["path"] or r["method"] not in item["targets"] or not r["method"].startswith("H264"):
                continue
            key=r["method"]
            paths=list(pool.glob("*_"+name+"_"+key+"/video.264"))
            assert len(paths)==1
            path=paths[0]
            assert path.stat().st_size==r["actual_bytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r["stream_sha256"][0]
            quality=h264(path,ref,y,evaluator)
            quality["historical_difference"]=quality["y_native"]-r["psnr_y"]
            result["h264"][key]=quality
        assert len(result["h264"])==3
        save(target,result)
        print(name,max(abs(v["historical_difference"]) for v in result["h264"].values()),flush=True)


if __name__=="__main__":
    main()
