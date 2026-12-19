"""E2.7 bit-packed latent stream with independently decodable precision map."""
import json
from pathlib import Path
import struct
import sys

import numpy as np
from probe_math import TOKENS, latent_view, token_view
sys.path.insert(0, str(Path(__file__).resolve().parents[2].parent/"experiment_1/codec"))
from lvc import pack, unpack, zstd

MAGIC = b"E27\x01"


def encode(path, latent, levels, widths):
    x = token_view(latent)
    channel_peak = np.abs(latent).max(axis=(1, 2, 3)).astype("<f4")
    packed = []
    reconstruction = np.empty_like(x)
    for level, width in enumerate(widths):
        selected = levels == level
        limit = (1 << (width-1))-1
        scale = np.tile(np.maximum(channel_peak/limit, 1e-12), 4)
        values = np.clip(np.rint(x[selected]/scale),-limit,limit).astype(np.int16)
        reconstruction[selected] = values*scale
        packed.append(pack(values, width))
    raw_map = np.packbits(
        ((levels[:, None] >> np.arange(2)) & 1).ravel(), bitorder="little"
    ).tobytes() if len(widths)>1 else b""
    stored_map = zstd(raw_map) if raw_map else b""
    raw = b"".join(packed)
    payload = zstd(raw)
    header = json.dumps(dict(widths=widths,map_bytes=len(stored_map),raw_size=len(raw)),
                        separators=(",", ":")).encode()
    prefix = MAGIC+struct.pack("<I",len(header))+header
    path.write_bytes(prefix + channel_peak.tobytes() + stored_map + payload)
    counts = dict(header=len(prefix), scales=channel_peak.nbytes, allocation=len(stored_map),
                  payload=len(payload), bytes=path.stat().st_size)
    assert counts["bytes"] == sum(counts[k] for k in ("header","scales","allocation","payload"))
    return latent_view(reconstruction), counts


def decode(path):
    data = path.read_bytes()
    assert data[:4] == MAGIC
    header_size, = struct.unpack_from("<I", data, 4)
    offset = 8 + header_size
    header = json.loads(data[8:offset])
    peak = np.frombuffer(data[offset:offset+64], dtype="<f4")
    offset += 64
    map_size = header["map_bytes"]
    if map_size:
        raw_map = zstd(data[offset:offset+map_size], (TOKENS*2+7)//8)
        bit_pairs = np.unpackbits(np.frombuffer(raw_map,dtype=np.uint8),bitorder="little").reshape(-1,2)
        levels = bit_pairs[:,0]+2*bit_pairs[:,1]
    else:
        levels = np.zeros(TOKENS,dtype=np.uint8)
    assert np.all(levels < len(header["widths"]))
    payload = zstd(data[offset+map_size:], header["raw_size"])
    x = np.empty((TOKENS,64),dtype=np.float32)
    cursor = 0
    for level, width in enumerate(header["widths"]):
        selected = levels == level
        count = int(selected.sum())*64
        size = (count*width+7)//8
        scale = np.tile(np.maximum(peak/((1<<(width-1))-1),1e-12),4)
        x[selected] = unpack(payload[cursor:cursor+size],width,count).reshape(-1,64)*scale
        cursor += size
    assert cursor == len(payload)
    return latent_view(x)


if __name__=="__main__":
    np.save(sys.argv[2], decode(Path(sys.argv[1])))
