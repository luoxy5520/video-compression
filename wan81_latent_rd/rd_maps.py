from pathlib import Path
import csv
import numpy as np
from media81 import (H, W, N, ROOT, concentration, decode_verify, encode, lp_model, percept,
                     pixel_mse, read, rgb, sha, time_sum, write, yframes)


def folder(r):
    return ROOT/"results"/"maps"/r["sample"]/f's{r["total"]}_k{r["step"]:02}'


def trace(r):
    out = folder(r)
    cache = out / "trace.npz"
    if cache.exists():
        with np.load(cache) as data:
            return data["bits"]
    bit = encode(r["raw"],out,trace=True)
    assert sha(bit) == r["verified"]["bit_sha256"], f"Instrumented stream mismatch: {out}"
    rec = decode_verify(out)
    assert sha(rec) == r["verified"]["decoded_sha256"]
    attrs = np.fromfile(out/"macroblocks.bin",dtype="<i8").reshape(-1,7)
    assert attrs.shape == (N*30*52,7)
    f,y,x = attrs[:,:3].T
    order = np.ravel_multi_index((f,y,x),(N,30,52))
    assert len(np.unique(order)) == len(order)
    attrs = attrs[np.argsort(order),3:].reshape(N,30,52,4)
    # MP4 length-prefixed video packets in display order. Annex B framing is accounted separately.
    import subprocess, json
    frames = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_frames","-show_entries","frame=pts,pkt_size,pict_type","-of","json",str(out/"video.mp4")]))["frames"]
    frames.sort(key=lambda s:int(s["pts"]))
    assert len(frames) == N and len(set(v["pts"] for v in frames))==N
    bits = attrs[...,0]
    packet_bits = np.array([int(v["pkt_size"])*8 for v in frames])
    overhead = packet_bits-bits.sum((1,2))
    write(out/"accounting.json",dict(packet_bits=packet_bits.tolist(),frame_types=[v["pict_type"] for v in frames],
          overhead_by_frame=overhead.tolist(),annexb_minus_packets=bit.stat().st_size*8-int(packet_bits.sum()),
          annexb_bits=bit.stat().st_size*8, mb_attributed_bits=int(bits.sum()),
          energy_definition="sum of squared transmitted quantized luma transform coefficients"))
    np.savez_compressed(out/"trace.partial.npz",bits=bits.astype(np.int32),mb_type=attrs[...,1].astype("u1"),
          luma_nnz=attrs[...,2].astype("u2"),luma_coded_residual_energy=attrs[...,3])
    (out/"trace.partial.npz").replace(cache)
    (out/"macroblocks.bin").unlink()
    rec.unlink()
    return bits


def main():
    inputs = read(ROOT/"results/inputs.json")
    model = lp_model()
    summary=[]
    for end in (r for r in inputs if r["step"]==r["total"]):
        endpoint_bits = trace(end)
        reference = rgb(end["decoded"])
        total_bits = Path(end["bit"]).stat().st_size*8
        for r in (a for a in inputs if a["sample"]==end["sample"] and a["total"]==end["total"] and a!=end):
            out = folder(r)
            if not (out/"diagnostic.json").exists():
                bits = trace(r)
                source_mse = pixel_mse(r["raw"],end["raw"])
                mse = pixel_mse(r["decoded"],end["decoded"])
                decoded = rgb(r["decoded"])
                vals, maps = percept(model,decoded,reference,spatial=True)
                assert abs(mse.mean()-r["delivery_y_mse"]) < 1e-6
                assert abs(vals.mean()-r["delivery_lpips"]) < 3e-5
                # Average absolute error of consecutive frame differences in [0,1] decoded RGB.
                err = decoded.to(dtype=__import__("torch").int16)-reference
                temporal = (err[1:]-err[:-1]).abs().float().mean((1,2,3)).numpy()/255.
                delivery = time_sum(maps.astype("float64"))/N
                rate = time_sum(bits.astype("float64")-endpoint_bits)/total_bits
                oracle = delivery+0.05*rate
                motion = np.abs(np.diff(yframes(end["raw"]).astype("int16"),axis=0)).mean()/255.
                transformed = {name:concentration(m) for name,m in
                    [("source_y",time_sum(source_mse)),("delivery_y",time_sum(mse)),
                     ("delivery_lpips",delivery),("mb_bits",time_sum(bits))]}
                with np.load(out/"trace.npz") as data:
                    transformed["coded_residual_energy"]=concentration(time_sum(data["luma_coded_residual_energy"]))
                np.savez_compressed(out/"maps.npz",oracle=oracle,relative_local_bits=rate,
                    delivery_lpips=delivery,delivery_y=time_sum(mse)/(N*30*52),
                    source_y=time_sum(source_mse)/(N*30*52))
                metric=dict(sample=r["sample"],category=r["category"],total=r["total"],step=r["step"],
                    sigma=r["sigma"],progress=r["progress"],source_frame_motion=float(motion),
                    lpips=float(vals.mean()),worst_lpips=float(vals.max()),y_mse=float(mse.mean()),
                    delivery_temporal=float(temporal.mean()),lpips_frames=vals.tolist(),
                    delivery_temporal_frames=temporal.tolist(),concentration=transformed)
                write(out/"diagnostic.json",metric)
            m=read(out/"diagnostic.json")
            row={k:v for k,v in m.items() if not isinstance(v,(dict,list))}
            for name,v in m["concentration"].items():
                for axis in ("space","time"):
                    for p,val in v[axis].items():
                        row[f"{name}_{axis}_{p}"]=val
            summary.append(row)
            print("MAP_OK",r["sample"],r["total"],r["step"],flush=True)
    assert len(summary)==72
    write(ROOT/"results/stage1_maps.json",summary)
    with (ROOT/"results/stage1_maps.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)


if __name__=="__main__":
    main()
