import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,time,json
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,decode,sha
from diagnose import records,tensor,save
while not (R/'metrics/resume_full_pipeline.json').exists():time.sleep(20)
torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
folder=R/'profiling/hem';folder.mkdir(exist_ok=True);x=tensor(records()[1][0]);rows=[]
with torch.no_grad():
 for name in ('H5','H5_noSpatial'):
  ck=R/f'artifacts/resume/{name}/model.pt'
  for device in ('cpu','cuda'):
   m,c=load(ck);m.to(device).eval();m.audit=False;xx=x.to(device);path=folder/f'{name}_{device}.bin';encode(path,m,xx,sha(ck))
   for repeat in range(5):
    if device=='cuda':torch.cuda.synchronize()
    t=time.perf_counter();stats,z=encode(path,m,xx,sha(ck))
    if device=='cuda':torch.cuda.synchronize()
    enc=time.perf_counter()-t;t=time.perf_counter();zz,_=decode(path,m,sha(ck))
    if device=='cuda':torch.cuda.synchronize()
    dec=time.perf_counter()-t;assert torch.allclose(z,zz,atol=2e-6,rtol=0);rows.append(dict(model=name,device=device,repeat=repeat,encode_seconds=enc,decode_seconds=dec,actual_bytes=stats['actual_bytes'],spatial_groups_per_slice=2 if c['config']['spatial'] else 1,hyper_channels=c['config']['hyper'],scope='same initialization and 5k joint budget; latency points are not claimed equal-quality'))
   if device=='cuda':
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,with_flops=True) as p:encode(path,m,xx,sha(ck));torch.cuda.synchronize()
    p.export_chrome_trace(str(folder/f'{name}_trace.json'));events=[e for e in p.events() if e.device_type==torch.autograd.DeviceType.CUDA and not any(k in e.name.lower() for k in ('memcpy','memset'))];save(folder/f'{name}_kernel_summary.json',dict(kernel_launches=len(events),compute_gpu_us=sum(e.device_time_total for e in events),groups_per_slice=2 if c['config']['spatial'] else 1))
   del m
 save(folder/'timings.json',rows)
save(R/'metrics/resume_hem_profile.json',dict(state='complete',models=['H5','H5_noSpatial'],actual_entropy_coding=True));print('HEM_PROFILE_COMPLETE',flush=True)
