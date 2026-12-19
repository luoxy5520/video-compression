"""Instrument upstream Wan without modifying historical source or weights."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
WAN = Path('/home/luoxiangyu/Wan2.1')
sys.path[:0] = [str(WAN), str(WAN / 'experiments/baseline17')]
from run_remote_baseline17 import sdpa
import wan.modules.model as wm
from wan.text2video import WanT2V, FlowUniPCMultistepScheduler
from wan.configs import WAN_CONFIGS

QUICK = ['sample_0000', 'sample_0020', 'sample_1004', 'sample_1024', 'sample_1028', 'sample_1032']
KEYS = {4, 6, 8, 10, 12, 14, 16, 20}

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)

def stats(x, previous):
    a = x.float().cpu()
    f = torch.fft.fft2(a, norm='ortho').abs().square()
    fy = torch.fft.fftfreq(a.shape[-2])[:, None]
    fx = torch.fft.fftfreq(a.shape[-1])[None, :]
    mask = (fx.square() + fy.square()).sqrt() > .25
    corrs = []
    for i in range(a.shape[2] - 1):
        l, r = a[:, :, i].flatten(), a[:, :, i+1].flatten()
        l, r = l-l.mean(), r-r.mean()
        corrs.append(float((l*r).sum() / (l.norm()*r.norm()).clamp_min(1e-8)))
    return dict(delta=None if previous is None else float((a-previous).norm()/a.norm().clamp_min(1e-8)),
                cosine=None if previous is None else float(torch.nn.functional.cosine_similarity(a.flatten(), previous.flatten(), dim=0)),
                high_frequency_energy=float(f[..., mask].sum()/f.sum().clamp_min(1e-8)),
                temporal_corr=sum(corrs)/len(corrs))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', nargs='+', default=QUICK)
    p.add_argument('--all-development', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    wm.flash_attention = sdpa  # Exactly the historical dataset backend.
    records = [r for r in json.loads((PROJECT/'experiment_2/dataset_manifest.json').read_text())['records'] if r['role']=='historical_development']
    records = records if a.all_development else [r for sid in a.samples for r in records if Path(r['path']).parent.name == sid]
    assert len(records) == (18 if a.all_development else len(a.samples))
    pipe = WanT2V(WAN_CONFIGS['t2v-1.3B'], '/mnt/data_hdd/models/Wan2.1-T2V-1.3B', t5_cpu=False)
    original = FlowUniPCMultistepScheduler.step
    original_decode = pipe.vae.decode
    state = {}
    def step(self, model_output, timestep, sample, *args, **kwargs):
        k = state['k'] + 1
        sigma = self.sigmas[state['k']].to(sample.device)
        clean = (sample-sigma*model_output).detach().float().cpu()
        row = dict(sample=state['sid'], k=k, sigma=float(sigma), timestep=float(timestep), **stats(clean, state.get('previous')))
        state['rows'].append(row)
        state['previous'] = clean
        if k in KEYS:
            torch.save(clean, state['folder']/f'x0_hat_{k:02d}.pt')
        result = original(self, model_output, timestep, sample, *args, **kwargs)
        state['k'] = k
        if k == 20:
            torch.save(result[0].detach().float().cpu(), state['folder']/'final_latent.pt')
        return result
    FlowUniPCMultistepScheduler.step = step
    # Generate retains exactly its historical denoising path; defer VAE to P1.
    pipe.vae.decode = lambda z: z
    try:
        for r in records:
            sid = Path(r['path']).parent.name
            folder = ROOT/'results/trajectories'/sid
            if (folder/'complete.json').exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            state.clear()
            state.update(k=0, sid=sid, folder=folder, rows=[])
            print(sid, 'START', flush=True)
            start = time.perf_counter()
            pipe.generate(r['prompt'], size=(832,480), frame_num=17, shift=8, sample_solver='unipc', sampling_steps=20, guide_scale=6, seed=r['seed'], offload_model=True)
            final = torch.load(folder/'final_latent.pt', weights_only=True)
            old = torch.load(r['path'], map_location='cpu', weights_only=True).float().reshape_as(final)
            difference = final-old
            gate = dict(sample=sid, max_abs=float(difference.abs().max()), mse=float(difference.square().mean()), exact=bool(torch.equal(final,old)), seconds=time.perf_counter()-start,
                        reference='same-trajectory final_latent.pt; x0_hat_20 stored separately',
                        config=dict(shift=8,guide_scale=6,seed=r['seed'],steps=20,attention='historical SDPA'), source=r)
            save(folder/'stats.json', state['rows'])
            save(folder/'complete.json', gate)
            print(json.dumps(gate), flush=True)
            if gate['max_abs'] > 1e-4:
                raise RuntimeError(f'{sid}: historical reproduction differs substantially; inspect before continuing')
    finally:
        FlowUniPCMultistepScheduler.step = original
        pipe.vae.decode = original_decode
    folders = sorted((ROOT/'results/trajectories').glob('*/complete.json'))
    save(ROOT/'results/gate0_repro.json', [json.loads(f.read_text()) for f in folders])
    rows = [r for f in folders for r in json.loads((f.parent/'stats.json').read_text())]
    with (ROOT/'results/p1_trajectory_stats.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main()
