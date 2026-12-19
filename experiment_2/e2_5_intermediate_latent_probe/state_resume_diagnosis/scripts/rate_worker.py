"""Fresh-process decoding; numpy + original CPU LVC1 only, no model import."""
import importlib.util
import json
import sys
import struct
import tempfile
from pathlib import Path
import numpy as np

def codec():
    path = Path(__file__).resolve().parents[4] / 'codec/lvc.py'
    spec = importlib.util.spec_from_file_location('d1_lvc', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

if __name__ == '__main__':
    jobs=json.loads(Path(sys.argv[1]).read_text())
    for job in jobs:
        np.save(job['output'], codec().decode(job['stream']))
    # UPC1 has a fixed payload order: model_outputs, then last_sample.
    # Scalar timestep/order/index values live in its JSON header.
    bundle=Path(sys.argv[1]).parent/'history.unipc'
    if bundle.exists():
        blob=bundle.read_bytes();assert blob[:4]==b'UPC1'
        n=struct.unpack('<I',blob[4:8])[0];header=json.loads(blob[8:8+n]);offset=8+n;decoded={}
        with tempfile.TemporaryDirectory() as directory:
            for field in ('model_outputs','last_sample'):
                entries=header['fields'][field]
                if not isinstance(entries,list):entries=[entries]
                for entry in entries:
                    if not isinstance(entry,dict):continue
                    length=entry['bytes'];path=Path(directory)/entry['stream']
                    path.write_bytes(blob[offset:offset+length]);offset+=length
                    decoded[Path(entry['stream']).stem]=codec().decode(path)
        assert offset==len(blob)
        np.savez(bundle.with_suffix('.decoded.npz'),**decoded)
