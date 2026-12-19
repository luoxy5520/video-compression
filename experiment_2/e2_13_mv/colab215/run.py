import argparse, json, math, subprocess
from pathlib import Path
import numpy as np
import torch
import lpips
from vae import WanVAE

def cases(x,z,seed):
    e=z-x
    for i in range(16):
        a=z.copy();a[i]=x[i]
        yield 'channel'+str(i),a
    for i in range(5):
        a=z.copy();a[:,i]=x[:,i]
        yield 'time'+str(i),a
    for s in (.25,.5,.75,-1):
        yield 'error_scale'+str(s),x+s*e
    yield 'zero_restored',np.where(z==0,x,z)
    yield 'dc_restored',z-e.mean((2,3),keepdims=True)
    f=np.fft.fft2(e)
    r=np.hypot(np.fft.fftfreq(60)[:,None],np.fft.fftfreq(104))
    for k,mask in [('low',r<=.15),('middle',(r>.15)&(r<.4)),('high',r>=.4)]:
        yield k+'_restored',z-np.fft.ifft2(f*mask).real
    rng=np.random.default_rng(seed)
    yield 'shuffled',x+rng.permuted(e.reshape(16,5,-1),axis=2).reshape(e.shape)
    yield 'sign_flip',x+e*rng.choice([-1,1],size=e.shape)

def y_channel(rgb):
    command = "ffmpeg -v error -f rawvideo -pix_fmt rgb24 -s 832x480 -r 16 -i pipe:0 -vf scale=in_range=full:out_range=limited:out_color_matrix=bt709 -pix_fmt yuv420p -f rawvideo pipe:1"
    raw = subprocess.run(command.split(), input=rgb.tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(17, -1)[:, :480*832].astype(np.float32)

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    vae = WanVAE(vae_pth=str(args.root/"Wan2.1_VAE.pth"), device=device,
                 dtype=dtype)
    metric = lpips.LPIPS(net="alex").to(device).eval()
    def decode(a):
        with torch.autocast("cuda", dtype=dtype, enabled=device.startswith("cuda"), cache_enabled=False):
            z = vae.decode([torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32)).to(device)])[0]
        return ((z.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).contiguous().cpu().numpy()
    def rgb(a):
        return torch.from_numpy(a.copy()).permute(0,3,1,2).to(device).float()/127.5-1
    manifest = json.loads((args.root/"inputs.json").read_text())
    for item in manifest[:args.limit]:
        name = item["sample"]
        x = np.load(args.root/item["reference"])
        ref = decode(x)
        ref_y = y_channel(ref)
        for budget in ("35000","80000"):
            z = np.load(args.root/item[budget])
            dest = args.out/f"{name}_{budget}.json"
            results = json.loads(dest.read_text()) if dest.exists() else {}
            if any(r.get("device") != device or r.get("dtype") != str(dtype) for r in results.values()):
                raise ValueError(f"{dest} contains results from a different device or precision")
            for name_case,a in [("base",z), *cases(x,z,int(name[-4:])+21500)]:
                if name_case in results or (args.smoke and name_case not in {"base","high_restored"}):
                    continue
                img = decode(a)
                mse = float(np.mean((ref_y-y_channel(img))**2))
                scores = [metric(rgb(ref[k:k+4]),rgb(img[k:k+4])).flatten().cpu() for k in range(0,17,4)]
                results[name_case] = dict(psnr_y=10*math.log10(255**2/max(mse,1e-30)),
                    lpips=float(torch.cat(scores).mean()), latent_mse=float(np.mean((x-a)**2)),
                    rgb_mse=float(np.mean((ref.astype(np.float32)-img)**2)), device=device, dtype=str(dtype))
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(results,indent=2))
                tmp.replace(dest)
                print(name,budget,name_case,flush=True)

if __name__ == "__main__":
    main()
