import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from preflight81 import BYTES, ROOT, read, sha, write

H, W, N = 480, 832, 81
JM = Path(os.environ.get("WAN_RD_JM_KIT","jm-kit")).resolve()
FRAME = H * W * 3 // 2


def cmdlog(folder, name, args, env=None):
    args = [str(v) for v in args]
    start = time.perf_counter()
    with (folder / (name + ".stdout")).open("wb") as out, (folder / (name + ".stderr")).open("wb") as err:
        p = subprocess.run(args, stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env,cwd=folder)
    write(folder / (name + ".json"), dict(argv=args, wall_s=time.perf_counter()-start, exit=p.returncode))
    if p.returncode:
        raise RuntimeError(f"{name}: {(folder/(name + '.stderr')).read_text()[-1200:]}")


def encode(raw, folder, trace=False):
    folder.mkdir(parents=True, exist_ok=True)
    color = ["-color_range","tv","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709"]
    mp4, bit = folder / "video.mp4", folder / "video.264"
    env = os.environ.copy()
    if trace:
        env.update(LD_LIBRARY_PATH=str(ROOT / "codec/install/lib") + ":" + env.get("LD_LIBRARY_PATH",""),
                   DIT81_MB_TRACE=str(folder / "macroblocks.bin"))
    opts = read(ROOT / "config/experiment.json")["encoder"]
    cmdlog(folder,"encode",["ffmpeg","-nostdin","-hide_banner","-v","info","-xerror","-y",
        "-threads","1","-f","rawvideo","-pixel_format","yuv420p","-video_size","832x480",
        "-framerate","16",*color,"-i",raw,"-frames:v","81","-an","-c:v","libx264",
        "-preset",opts["preset"],"-profile:v",opts["profile"],"-qp",opts["qp"],"-x264-params",
        opts["x264_params"],"-pix_fmt","yuv420p",*color,"-movflags","+faststart",mp4],env)
    cmdlog(folder,"annexb",["ffmpeg","-nostdin","-loglevel","error","-xerror","-y","-i",mp4,
        "-c","copy","-bsf:v","h264_mp4toannexb","-f","h264",bit])
    return bit


def decode_verify(folder, keep_raw=True):
    decoded = folder / "decoded.yuv"
    for name, source, dest in [("decode",folder/"video.264",decoded),
                               ("mp4_decode",folder/"video.mp4",folder/"mp4.yuv")]:
        cmdlog(folder,name,["ffmpeg","-nostdin","-v","error","-xerror","-y","-threads","1",
            "-i",source,"-pix_fmt","yuv420p","-f","rawvideo",dest])
    cmdlog(folder,"jm_decode",[JM/"linux/JM/bin/ldecod.exe","-d",JM/"JM-backend/cfg/decoder.cfg",
        "-p",f"InputFile = {folder/'video.264'}","-p",f"OutputFile = {folder/'jm.yuv'}","-p",'RefFile = ""'])
    digest = sha(decoded)
    assert decoded.stat().st_size == BYTES
    for copy in [folder/"mp4.yuv",folder/"jm.yuv"]:
        assert sha(copy) == digest
        copy.unlink()
    cmdlog(folder,"ffprobe",["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=codec_name,profile,width,height,avg_frame_rate,nb_read_frames",
        "-of","json",folder/"video.mp4"])
    s = read(folder/"ffprobe.stdout")["streams"][0]
    assert (s["codec_name"],s["profile"],s["width"],s["height"],s["avg_frame_rate"],int(s["nb_read_frames"])) == ("h264","High",W,H,"16/1",N)
    write(folder/"verified.json",dict(decoded_sha256=digest, bit_sha256=sha(folder/"video.264"),
        mp4_sha256=sha(folder/"video.mp4"),dual_decode_exact=True,mp4_decode_exact=True,stream=s))
    return decoded


def rgb(path, count=N):
    args = ["ffmpeg","-nostdin","-v","error","-xerror","-threads","1","-filter_threads","1",
            "-f","rawvideo","-pixel_format","yuv420p","-video_size","832x480","-framerate","16",
            "-i",str(path),"-vf","scale=in_range=limited:out_range=full:in_color_matrix=bt709",
            "-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
    raw = subprocess.check_output(args)
    assert len(raw) == count*H*W*3
    return torch.from_numpy(np.frombuffer(raw,np.uint8).copy().reshape(count,H,W,3)).permute(0,3,1,2)


def yframes(path):
    return np.memmap(path, mode="r", dtype="u1", shape=(N,FRAME))[:,:H*W].reshape(N,H,W)


def lp_model():
    import lpips
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return lpips.LPIPS(net="alex",version="0.1",eval_mode=True).eval().cuda()


def pixel_mse(src, target):
    return np.square(yframes(src).astype("float32")-yframes(target)).reshape(N,30,16,52,16).mean((2,4),dtype=np.float64)


def time_sum(x):
    return np.concatenate([x[:1],x[1:].reshape(20,4,*x.shape[1:]).sum(1)],axis=0)


def concentration(x):
    values = {}
    for name, mass, cost in [("space",x.sum(0).ravel(),np.ones(1560)),
                             ("time",x.sum((1,2)),np.array([1]+[4]*20))]:
        order = np.argsort(-mass/cost,kind="stable")
        budget = np.r_[0,np.cumsum(cost[order])/cost.sum()]
        accumulated = np.r_[0,np.cumsum(mass[order])]
        values[name] = {str(p): float(np.interp(p,budget,accumulated)/accumulated[-1])
                        if accumulated[-1]>0 else None for p in (.1,.25,.5)}
        values[name+"_curve"] = [list(budget),list(accumulated/accumulated[-1])] if accumulated[-1]>0 else None
    return values


def axis_distribution(out_size, in_size, device):
    # Overlap of equal cells in normalized frame coordinates; each column sums to one.
    lo = torch.arange(in_size, device=device)[None,:]/in_size
    left = torch.arange(out_size, device=device)[:,None]/out_size
    return (torch.minimum(lo+1/in_size,left+1/out_size)-torch.maximum(lo,left)).clamp_min(0)*in_size


@torch.inference_mode()
def percept(model, source, target, spatial=False):
    frames, maps = [], []
    for i in range(0,len(source),2):
        a = source[i:i+2].cuda().float()/127.5-1
        b = target[i:i+2].cuda().float()/127.5-1
        if spatial:
            fa,fb = model.net(model.scaling_layer(a)),model.net(model.scaling_layer(b))
            grid = torch.zeros(len(a),30,52,device=a.device)
            for j in range(model.L):
                norm = sys.modules["lpips"].normalize_tensor
                field = model.lins[j]((norm(fa[j])-norm(fb[j])).square())[:,0]
                h,w = field.shape[-2:]
                grid += axis_distribution(30,h,a.device) @ field @ axis_distribution(52,w,a.device).T / (h*w)
            maps.append(grid.cpu().numpy())
        frames.extend(model(a,b).flatten().cpu().tolist())
    if spatial:
        maps = np.concatenate(maps)
        np.testing.assert_allclose(maps.sum((1,2)),frames,rtol=1e-4,atol=2e-6)
    return np.asarray(frames),maps
