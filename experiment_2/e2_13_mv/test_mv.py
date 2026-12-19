"""E213 fixed geometry. Motion indices followed by a nested E210 residual stream."""
import csv
import struct
import sys
import tempfile
import zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'e2_10_rd'))
from entropy import decode, compress, transform, MODES, SHAPE
from expand import step_for

C,T,H,W = SHAPE
B = 4
OFF = [(0,0)] + [(i,j) for i in range(-2,3) for j in range(-2,3) if i or j]


def search(q):
    ref = np.pad(q[:,:-1].astype(np.int16), ((0,0),(0,0),(2,2),(2,2)), mode='edge')
    costs = []
    for i,j in OFF:
        err = np.abs(q[:,1:] - ref[:,:,2+i:2+i+H,2+j:2+j+W])
        costs.append(err.reshape(C,T-1,H//B,B,W//B,B).sum((0,3,5)))
    return np.argmin(costs, axis=0).astype(np.uint8)


def compensate(x, mv, inverse=False):
    out = x.copy()
    for t, idx in enumerate(mv,1):
        dy,dx = np.asarray(OFF)[idx.repeat(B,0).repeat(B,1)].transpose(2,0,1)
        y = np.clip(np.arange(H)[:,None]+dy,0,H-1)
        col = np.clip(np.arange(W)+dx,0,W-1)
        ref = (out if inverse else x)[:,t-1]
        pred = ref[:,y,col]
        out[:,t] = x[:,t]+pred if inverse else x[:,t]-pred
    return out


def unpack(path):
    data = path.read_bytes()
    magic,n = struct.unpack_from('<4sI',data)
    assert magic == b'E213'
    mv = np.frombuffer(zlib.decompress(data[8:8+n]),np.uint8).reshape(T-1,H//B,W//B)
    inner = data[8+n:]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'res.bin'
        p.write_bytes(inner)
        res,_ = decode(p)
    q = compensate(res,mv,True)
    peak = np.frombuffer(inner[14:78],'<f4').reshape(C,1,1,1)
    return q, q*step_for(peak,struct.unpack_from('<d',inner,6)[0])


def run(p):
    data = p.read_bytes()
    q,x = decode(p)
    mv = search(q)
    side = zlib.compress(mv.tobytes(),9)
    res = compensate(q,mv)
    streams = []
    for mode in ('channel_i8','space_x'):
        payload,_ = compress(transform(res,mode))
        streams.append(b'E210'+bytes([MODES.index(mode),1])+data[6:78]+payload)
    best = min(streams,key=len)
    dst = ROOT/'streams'/p.parent.name/p.name
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_bytes(struct.pack('<4sI',b'E213',len(side))+side+best)
    a,b = unpack(dst)
    assert np.array_equal(a,q) and np.array_equal(b,x)
    return [p.parent.name,p.stem,len(data),len(best),8+len(side),dst.stat().st_size,
            np.count_nonzero(mv),mv.size,MODES[data[4]],MODES[best[4]]]


if __name__ == '__main__':
    with (ROOT/'mv.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow('sample,budget,base,residual,overhead,total,moved,blocks,baseline_mode,residual_mode'.split(','))
        for row in csv.DictReader((ROOT/'metrics.csv').open()):
            if row['label'].isdigit():
                p = ROOT.parent/'e2_11_rans'/'results'/row['sample']/(row['label']+'.bin')
                result = run(p)
                assert result[2] == int(row['bytes'])
                w.writerow(result)
                f.flush()
