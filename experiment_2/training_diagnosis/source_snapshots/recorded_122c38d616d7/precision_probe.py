"""Frozen-parameter finite precision sweep, with plain vs reference-normalized priors.
No optimizer, no VAE, no new neural weights. Actual coded q remains bounded at +/-255.
"""
from common import *
from temporal_entropy_model import Temporal,load_temporal
from rate_diagnostics import temporal_rates
import subprocess
source=ROOT/'checkpoints/extensions/P3_D42_1000/P3.pt';base,c=load_temporal(source);source_id=sha(source)
records=[r for r in json.loads((E2/'dataset_manifest.json').read_text())['records'] if r['role']=='historical_development' and r['exists']];assert len(records)==18
inputs={r['path']:r['file_sha256'] for r in json.loads((E2.parent/'experiment_1/results/input_manifest.json').read_text())}
out=ROOT/'results/precision_probe';out.mkdir(exist_ok=True);cks=ROOT/'checkpoints/extensions';cks.mkdir(exist_ok=True)
def state_hash(state):
    h=hashlib.sha256()
    for name,tensor_ in sorted(state.items()):h.update(name.encode());h.update(str(tensor_.dtype).encode());h.update(str(tuple(tensor_.shape)).encode());h.update(tensor_.contiguous().numpy().tobytes())
    return h.hexdigest()
original_hash=state_hash(base.state_dict());models=[]
for step,tag in [(.075,'075'),(.05,'050'),(.025,'025')]:
    for normalized in (False,True):
        name=f'Q{tag}_'+('norm' if normalized else 'plain');cfg=dict(c['config'],step=step)
        if normalized:cfg['reference_step']=c['config']['step']
        ckdir=cks/name;ckdir.mkdir(exist_ok=True);ck=ckdir/'P3.pt'
        if ck.exists():
            m,saved=load_temporal(ck);assert saved['source_sha256']==source_id and saved['config']==cfg
        else:
            m=Temporal(cfg,c['mode']).eval().requires_grad_(False);restore_state(m,c['state'])
            atomic_torch(ck,dict(config=cfg,mode=c['mode'],state=m.state_dict(),step=c['step'],train_paths=c['train_paths'],source_sha256=source_id,lambda_z=c['lambda_z'],frozen_parameter_probe=True,steps_added=0,source_state_sha256=original_hash,experiment_note='frozen P3_D42_1000 neural weights;finite step/range control;reference normalization changes probability/hyper input units only'))
        assert state_hash(m.state_dict())==original_hash;m.requires_grad_(False);models.append((name,m,ck,sha(ck),normalized))
save(out/'source_snapshot.json',dict(source_checkpoint_sha256=source_id,neural_state_sha256=original_hash,scripts={p.name:sha(p) for p in (ROOT/'scripts').glob('*.py')},configurations=[dict(name=n,checkpoint_sha256=d,config=m.config,neural_parameters=sum(p.numel() for p in m.parameters())) for n,m,k,d,z in models]))
rows=[];baseline_checks=[]
with torch.no_grad():
    for idx,r in enumerate(records):
        assert sha(r['path'])==inputs[r['path']];x=tensor(r)
        original=ROOT/'results/extension_evaluation/d42_pixel'/f'{idx:02d}_P3_D42_1000_P3/video.bin';reencoded=out/f'baseline_{idx:02d}.bin';base.compress_video(x,reencoded,source_id);assert original.read_bytes()==reencoded.read_bytes();baseline_checks.append(dict(video=r['path'],original_stream_exact=True))
        canonical={}
        for name,m,ck,digest,normalized in models:
            path=out/f'{idx:02d}_{name}.bin';fixed=m.fixed_sequence(x);stats=m.compress_fixed(fixed,list(x.shape[-2:]),path,digest);q,z=m.decompress_video(path,digest)
            assert torch.equal(q,torch.cat([f[0] for f in fixed])) and torch.equal(z,torch.cat([m.base.gs(f[0]) for f in fixed]))
            step=m.config['step']
            if not normalized:
                canonical[step]=(q,z);atomic_torch(out/f'canonical_{idx:02d}_{name}.pt',dict(q=q.to(torch.int16),z=z,video=r['path'],step=step))
            else:assert torch.equal(q,canonical[step][0]) and torch.equal(z,canonical[step][1])
            if idx==0:
                target=out/f'{name}_independent.pt';subprocess.run([sys.executable,str(ROOT/'scripts/temporal_entropy_model.py'),str(ck),str(path),str(target)],check=True);d=torch.load(target,weights_only=True);assert torch.equal(d['q'],q) and torch.equal(d['z'],z)
            raw=torch.cat([m.base.ga[0](frame[None])/step for frame in x]);limit=m.config['limit']
            row=dict(method=name,video=r['path'],coding_step=step,coding_limit=limit,reference_step=m.config.get('reference_step'),normalized_prior=normalized,actual_bytes=stats['actual_bytes'],latent_mse=(z-x).double().square().mean().item(),canonical_abs_max=float(q.abs().max()),preclamp_abs_max=float(raw.abs().max()),clipped_fraction=float((raw.abs()>limit).double().mean()),main_bytes=sum(v['main'] for v in stats['slices']),hyper_bytes=sum(v['hyper'] for v in stats['slices']),metadata_bytes=stats['metadata_bytes'],stream_sha256=stats['sha256'],checkpoint_sha256=digest,neural_state_sha256=original_hash,all_neural_parameters_frozen=True,steps_added=0,real_decode=True,independent_decode_first_video=idx==0,within_step_canonical_symbols_and_latents_exact=True,rate_diagnostics=temporal_rates(m,fixed,stats['slices']),pixel_quality='NOT RUN in CPU preflight;queued nativeVAE evaluation',scope='18 historical development videos;no sealed test access')
            assert row['main_bytes']+row['hyper_bytes']+row['metadata_bytes']==row['actual_bytes'];rows.append(row);save(out/'rows.json',rows);print(name,idx,row['actual_bytes'],row['latent_mse'],row['clipped_fraction'],flush=True)
save(out/'baseline_compatibility.json',baseline_checks);save(out/'status.json',dict(status='CPU_PREFLIGHT_COMPLETE_PIXEL_PENDING',configurations=6,rows=len(rows),historical_videos=18,all_neural_states_identical=True,source_reencoded_18_streams_exact=True,canonical_range=255,min_step=.025,pixel_quality='NOT RUN',source_checkpoint_sha256=source_id))
