"""Actual stream sizes for marginal states and seed-conditioned corrections."""
import json
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from rate_worker import codec

def probe(folder, captured, final):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'rates.json').exists():return json.loads((folder/'rates.json').read_text())
    sigma=captured['sigma'];x=captured['xhat'];z=captured['z'];sync=captured['sync']
    eps=(z-(1-sigma)*x)/sigma
    tensors=dict(true_z=z,clean=x,initial_noise=captured['noise'],epsilon_hat=eps,
                 correction=z-sync,final=final)
    tensors['epsilon_correction']=eps-captured['noise']
    jobs=[];rows=[];lvc=codec()
    for name,tensor in tensors.items():
        a=tensor.float().numpy()
        for bits in (0,4,5,6):
            stream=folder/f'{name}_b{bits}.lvc1'
            lvc.encode(a,stream,dict(bits=bits,granularity='channel',percentile=100,temporal='none'),dict(algorithm='zstd'),{})
            jobs.append(dict(name=name,bits=bits,stream=str(stream),output=str(stream.with_suffix('.npy'))))
    # The receiver also needs numerical solver memory when history is retained.
    history={};history_jobs=[]
    for field in ('model_outputs','timestep_list','last_sample','lower_order_nums','this_order','_step_index','_begin_index'):
        value=captured['history'][field]
        seq=value if isinstance(value,list) else [value];encoded=[]
        for i,v in enumerate(seq):
            if isinstance(v,torch.Tensor) and v.numel()>1:
                assert v.ndim==5 and v.dtype==torch.float32
                stream=folder/f'history_{field}_{i}.lvc1'
                lvc.encode(v.numpy(),stream,dict(bits=0),dict(algorithm='zstd'),{})
                job=dict(name=f'history_{field}_{i}',bits=0,stream=str(stream),output=str(stream.with_suffix('.npy')))
                history_jobs.append((job,v.numpy()));encoded.append(dict(stream=stream.name,bytes=stream.stat().st_size))
            else:encoded.append(v.item() if isinstance(v,torch.Tensor) else v)
        history[field]=encoded if isinstance(value,list) else encoded[0]
    manifest=json.dumps(dict(version=1,fields=history,shared_schedule='Wan UniPC 20 shift8',sigma=sigma),sort_keys=True,separators=(',',':')).encode()
    bundle=b'UPC1'+struct.pack('<I',len(manifest))+manifest+b''.join(Path(j['stream']).read_bytes() for j,v in history_jobs)
    (folder/'history.unipc').write_bytes(bundle)
    all_jobs=jobs+[j for j,v in history_jobs]
    (folder/'decode_jobs.json').write_text(json.dumps(all_jobs))
    subprocess.run([sys.executable,str(Path(__file__).with_name('rate_worker.py')),str(folder/'decode_jobs.json')],check=True)
    for j in jobs:
        rec=np.load(j['output']);a=tensors[j['name']].float().numpy()
        if j['bits']==0:assert np.array_equal(rec,a)
        mse=float(np.mean((rec.astype(np.float64)-a.astype(np.float64))**2))
        rows.append(dict(name=j['name'],bits=j['bits'],bytes=Path(j['stream']).stat().st_size,raw_bytes=a.nbytes,mse=mse,
                         nmse=mse/max(float(np.mean(a.astype(np.float64)**2)),1e-30),independent_process_decode=True))
    decoded_bundle=np.load(folder/'history.decoded.npz')
    for j,v in history_jobs:
        assert np.array_equal(np.load(j['output']),v)
        assert np.array_equal(decoded_bundle[Path(j['stream']).stem],v)
    joint=[]
    for bits in (0,4,5,6):
        clean=np.load(folder/f'clean_b{bits}.npy')
        delta=np.load(folder/f'correction_b{bits}.npy')
        # Same CUDA arithmetic as R1; do not call a FP32 subtraction lossless.
        rec=((1-sigma)*torch.from_numpy(clean).cuda()+sigma*captured['noise'].cuda()).cpu()+torch.from_numpy(delta)
        err=(rec-z).double().square().mean().item()
        protocol=dict(version=1,k=captured['k'],sigma=sigma,bits=bits,
                      shared_model_prompt_schedule=True,representation='xhat+seed+delta_z')
        header=b'SJC1'+struct.pack('<I',captured['seed'])+json.dumps(protocol,sort_keys=True,separators=(',',':')).encode()
        (folder/f'joint_b{bits}.header').write_bytes(header)
        size=sum((folder/f'{name}_b{bits}.lvc1').stat().st_size for name in ('clean','correction'))+len(header)
        joint.append(dict(bits=bits,bytes=size,protocol_bytes=len(header),state_mse=err,
                          state_max_abs=float((rec-z).abs().max()),with_preserved_history_bytes=size+len(bundle),
                          exact=bool(torch.equal(rec,z))))
    result=dict(marginal=rows,joint=joint,history_bytes=len(bundle),history_protocol_bytes=8+len(manifest),
                epsilon_seed_nmse=float((eps-captured['noise']).double().square().mean()/eps.double().square().mean()),
                z_sync_nmse=float((sync-z).double().square().mean()/z.double().square().mean()),
                epsilon_seed_cosine=float(torch.nn.functional.cosine_similarity(eps.flatten(),captured['noise'].flatten(),dim=0)))
    tmp=folder/'rates.json.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(folder/'rates.json')
    return result
