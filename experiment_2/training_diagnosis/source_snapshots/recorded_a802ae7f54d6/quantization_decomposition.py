"""CPU diagnosis: continuous-transform and quantization error, including signed cross term.
Actual decoded symbols/latents and frozen input hashes are checked first. No pixel/VAE call.
"""
from common import *
from temporal_entropy_model import load_temporal
import statistics
configs=[('P2_D42_low10000','P2','P2_D42_low10000'),('P2_D42_joint10000','P2','d42_joint'),('P2_D42_high10000','P2','P2_D42_high10000'),('P3_D42_1000','P3','d42_pixel')]
records=[r for r in json.loads((E2/'dataset_manifest.json').read_text())['records'] if r['role']=='historical_development' and r['exists']];assert len(records)==18
inputs={r['path']:r['file_sha256'] for r in json.loads((E2.parent/'experiment_1/results/input_manifest.json').read_text())}
out=ROOT/'results/quantization_decomposition';out.mkdir(exist_ok=True);rows=[]
with torch.no_grad():
    for folder,basename,evalname in configs:
        ck=ROOT/'checkpoints/extensions'/folder/(basename+'.pt');m,c=load_temporal(ck);digest=sha(ck);method=folder+'_'+basename
        measured={r['video']:r for r in json.loads((ROOT/'results/extension_evaluation'/evalname/'rows.json').read_text())}
        for idx,record in enumerate(records):
            assert sha(record['path'])==inputs[record['path']]
            x=tensor(record);ref=measured[record['path']];assert digest==ref['source_sha256']
            stream=ROOT/'results/extension_evaluation'/evalname/f'{idx:02d}_{method}'/'video.bin';assert sha(stream)==ref['stream_sha256'][0]
            actual_q,actual_z=m.decompress_video(stream,digest);ys=[];raws=[];continuous=[];hard=[];unclipped=[]
            step=c['config']['step'];limit=c['config']['limit']
            for frame in x:
                features=m.base.ga[0](frame[None]);raw=features/step;y=m.base.ga[1](features);q=y.round();raws.append(raw);ys.append(y);continuous.append(m.base.gs(y));hard.append(m.base.gs(q));unclipped.append(m.base.gs(raw))
            y=torch.cat(ys);raw=torch.cat(raws);z0=torch.cat(continuous);z1=torch.cat(hard);zu=torch.cat(unclipped)
            assert torch.equal(y.round(),actual_q) and torch.equal(z1,actual_z)
            a=z0.double()-x.double();b=z1.double()-z0.double();d0=a.square().mean().item();dq=b.square().mean().item();cross=2*(a*b).mean().item();dh=(z1.double()-x.double()).square().mean().item()
            assert abs(dh-(d0+dq+cross))<1e-12 and abs(dh-ref['latent_mse'])<1e-9
            row=dict(method=method,video=record['path'],checkpoint_sha256=digest,actual_bytes=ref['actual_bytes'],psnr_y_from_actual_stream=ref['psnr_y'],hard_latent_mse=dh,continuous_transform_including_clipping_mse=d0,quantization_propagation_mse=dq,signed_cross_term=cross,unclipped_continuous_transform_mse=(zu.double()-x.double()).square().mean().item(),preclamp_abs_max=float(raw.abs().max()),preclamp_saturation_fraction=float((raw.abs()>limit).double().mean()),zero_canonical_symbol_fraction=float((actual_q==0).double().mean()),canonical_abs_max=float(actual_q.abs().max()),coding_rounding_mse=float((y-y.round()).square().mean()),coding_step=step,coding_limit=limit,actual_symbols_and_latents_exact=True,pixel_scope='reused only after exact decoded latent equality; no new VAE evaluation')
            rows.append(row);save(out/'rows.json',rows);print(method,idx,dh,d0,dq,cross,flush=True)
summary=[]
for method in sorted({r['method'] for r in rows}):
    own=[r for r in rows if r['method']==method];summary.append(dict(method=method,videos=len(own),**{k:statistics.mean(r[k] for r in own) for k in ['actual_bytes','psnr_y_from_actual_stream','hard_latent_mse','continuous_transform_including_clipping_mse','quantization_propagation_mse','signed_cross_term','unclipped_continuous_transform_mse','preclamp_saturation_fraction','zero_canonical_symbol_fraction']},max_preclamp_abs=max(r['preclamp_abs_max'] for r in own)))
csvsave(out/'summary.csv',summary);save(out/'summary.json',dict(summary=summary,identity='D_hard = D_continuous + D_quant_propagation + signed_cross_term',scope='72 exact-stream checks on18 historical development videos;cross term retained;no causal or independent validation claim'))
save(out/'status.json',dict(status='COMPLETE',rows=len(rows),models=4,historical_videos=18,sealed_test='NOT OPENED'))
