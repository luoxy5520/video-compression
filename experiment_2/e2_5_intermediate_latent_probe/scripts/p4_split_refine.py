"""Split compression and fresh receiver denoising; counts protocol side bytes."""
import json
import struct
import numpy as np
import torch
from p0_export_trajectory import ROOT,save
from probe_runtime import Engine,Quality

def main():
    torch.set_num_threads(4);engine=Engine();q=Quality(engine.pipe.vae);rows=[]
    rates=json.loads((ROOT/'results/p2_rate_probe.json').read_text())
    scores={k:np.mean([r['actual_bytes']/next(b['actual_bytes'] for b in rates if b['sample']==r['sample'] and b['k']==20 and b['method']==r['method']) for r in rates if r['k']==k and r['method'] in ('INT4_none','INT5_none')]) for k in (8,10,12)}
    splits=sorted(scores,key=scores.get)[:2]
    save(ROOT/'results/p4_selection.json',dict(splits=splits,mean_byte_ratios=scores,rule='lowest average rate ratios among k=8,10,12; two split points, chosen only from development P2'))
    for complete in sorted((ROOT/'results/trajectories').glob('*/complete.json')):
        folder=complete.parent;sid=folder.name;record=json.loads(complete.read_text())['source']
        engine.context(record['prompt']);full=torch.load(folder/'final_latent.pt',weights_only=True);ref=q.decode(full)
        configs=[]
        for bits in (4,5):configs.append(('B_final',20,bits,0,'none'))
        for k in splits:
            for bits in (4,5):
                configs.append(('R0_direct',k,bits,0,'none'))
                for n in (2,4,21-k):
                    for noise in ('indep','sync'):configs.append(('R2',k,bits,n,noise))
            for n in (2,4,21-k):
                for noise in ('indep','sync'):configs.append(('R1_clean_skip',k,0,n,noise))
        for method,k,bits,n,noise in configs:
            target=ROOT/'results/refine'/sid/f'{method}_k{k}_b{bits}_n{n}_{noise}.json'
            if target.exists():rows.append(json.loads(target.read_text()));continue
            if bits:
                leaf=ROOT/'results/streams'/sid/f'k{k:02d}'
                clean=torch.from_numpy(np.load(leaf/f'INT{bits}_none.npy'))
                payload=(leaf/f'INT{bits}_none.lvc1').stat().st_size
            else:
                clean=torch.load(folder/f'x0_hat_{k:02d}.pt',weights_only=True);payload=0
            target.parent.mkdir(parents=True,exist_ok=True)
            # Sender/receiver agree on the model, prompt and fixed 20-step schedule.
            # Actual sidecar is persisted and charged; shared initial seed is 4B.
            header=struct.pack('<4sBBBB',b'E25A',1,k,n,bits)
            receiver_seed=record['seed'] if noise=='sync' else (record['seed']+20261204)%2**32
            if noise=='sync':header+=struct.pack('<I',receiver_seed)
            side=target.with_suffix('.header');side.write_bytes(header)
            if n:
                z,t=engine.run(record['seed'],n=n,clean=clean,k=k,receiver_seed=receiver_seed)
            else:z,t=clean,dict(dit_forward_calls=0,denoising_ms=0,step_ms=[])
            row=dict(sample=sid,method=method,k=k,bits=bits,receiver_steps=n,noise=noise,
                     receiver_seed=receiver_seed if n else None,payload_bytes=payload,protocol_bytes=len(header),
                     actual_bytes=payload+len(header) if bits else None,
                     shared_prompt_model_schedule=True,sender_saved_steps=20-k,
                     latent_mse=float((z-full).square().mean()),**t,**q.compare(ref,q.decode(z)))
            save(target,row);rows.append(row);print(sid,target.stem,'COMPLETE',flush=True)
    save(ROOT/'results/p4_split_refine.json',rows)

if __name__=='__main__':main()
