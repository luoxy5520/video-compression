"""Choose a predictor at fixed symbols, then compare byte compression with static channel rANS."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "e2_9_lossless"
sys.path.insert(0, str(PREV))
from expand import SHAPE
from run_budgets import BUDGETS
from expand import restore
from mixed_stream import zstd

MODES = ("channel_i8","delta_all","delta_x","delta_y","delta_xy","space_x")
SIZE = int(np.prod(SHAPE))
CHANNELS = SHAPE[0]
INDEX = np.repeat(np.arange(CHANNELS), SIZE//CHANNELS).tolist()


def transform(q, mode):
    symbols = q.astype(np.int8)
    if mode.startswith("delta"):
        symbols[:,1:] = np.diff(symbols,axis=1)
    if mode in ("delta_x","delta_xy","space_x"):
        symbols[:,:,:,1:] = np.diff(symbols,axis=3)
    if mode in ("delta_y","delta_xy"):
        symbols[:,:,1:] = np.diff(symbols,axis=2)
    return symbols


def compress(symbols):
    from compressai.ans import RansEncoder
    values = symbols.view(np.uint8).reshape(CHANNELS,-1)
    counts = np.stack([np.bincount(v,minlength=256) for v in values])
    freq = (counts * (65536-257) // values.shape[1]) + 1
    freq[np.arange(CHANNELS), counts.argmax(axis=1)] += 65535-freq.sum(axis=1)
    cdf = np.column_stack((np.zeros(CHANNELS,dtype=int),freq.cumsum(axis=1),
                           np.full(CHANNELS,65536))).tolist()
    blob = RansEncoder().encode_with_indexes(values.ravel().tolist(),INDEX,cdf,[258]*CHANNELS,[0]*CHANNELS)
    side = zstd(freq.astype("<u2").tobytes())
    return struct.pack("<I",len(side))+side+blob, len(side)+4


def decode(path):
    from compressai.ans import RansDecoder
    data = path.read_bytes()
    magic, mode, method, ratio = struct.unpack_from("<4sBBd", data)
    assert magic==b"E210"
    peak = np.frombuffer(data[14:78],"<f4").reshape(-1,1,1,1)
    raw = data[78:]
    if method:
        size, = struct.unpack_from("<I",raw)
        freq = np.frombuffer(zstd(raw[4:4+size],CHANNELS*256*2),"<u2").reshape(CHANNELS,256)
        cdf = np.column_stack((np.zeros(CHANNELS,dtype=np.int64),freq.astype(np.int64).cumsum(axis=1),
                               np.full(CHANNELS,65536))).tolist()
        values = RansDecoder().decode_with_indexes(raw[4+size:],INDEX,cdf,[258]*CHANNELS,[0]*CHANNELS)
        q = np.asarray(values,dtype=np.uint8).view(np.int8).reshape(SHAPE)
    else:
        q = np.frombuffer(zstd(raw,SIZE),np.int8).reshape(SHAPE)
    name = MODES[mode]
    for axis,active in [(2,name in ("delta_y","delta_xy")),(3,name in ("delta_x","delta_xy","space_x")),
                        (1,name.startswith("delta"))]:
        if active:
            q = np.cumsum(q,axis=axis,dtype=np.int8)
    from expand import step_for
    return q, q*step_for(peak,ratio)


def main():
    for item in json.loads((PREV/"inputs.json").read_text()):
        scene = ROOT/"results"/item["sample"]
        if (scene/"entropy.json").exists():
            continue
        rows = []
        for budget in BUDGETS:
            source = scene/f"channel_i8_{budget}.e29"
            q,_ = restore(source)
            data = source.read_bytes()
            end = 11+int.from_bytes(data[4:8],"little")
            peak = data[end:end+64]
            ratio = json.loads(data[11:end])["ratio"]
            lengths = {}
            smallest = {}
            for mode in MODES:
                symbols = transform(q,mode)
                ans,side = compress(symbols)
                for method,payload in enumerate((zstd(symbols.tobytes()),ans)):
                    blob = struct.pack("<4sBBd",b"E210",MODES.index(mode),method,ratio)+peak+payload
                    key = ("zstd","rans")[method]
                    lengths[key+"_"+mode] = len(blob)
                    if key not in smallest or len(blob)<len(smallest[key][0]):
                        smallest[key] = (blob, mode, side if method else 0)
            record = dict(budget=budget, lengths=lengths)
            for key,(blob,mode,side) in smallest.items():
                (scene/f"{key}_{budget}.bin").write_bytes(blob)
                record[key] = dict(mode=mode,bytes=len(blob),side=side)
            rows.append(record)
        (scene/"entropy.tmp").write_text(json.dumps(rows,indent=2))
        print(scene.name,"encoded",flush=True)
    subprocess.run([sys.executable,__file__,"verify"],check=True)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:
        for scene in sorted((ROOT/"results").glob("sample_*")):
            for budget in BUDGETS:
                q,z = restore(scene/f"channel_i8_{budget}.e29")
                for method in ("zstd","rans"):
                    q2,z2 = decode(scene/f"{method}_{budget}.bin")
                    np.testing.assert_array_equal(q,q2)
                    np.testing.assert_array_equal(z,z2)
            if (scene/"entropy.tmp").exists():
                (scene/"entropy.tmp").replace(scene/"entropy.json")
            print(scene.name,"verified",flush=True)
    else:
        main()
