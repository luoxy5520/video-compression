import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,time,json
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,decode,sha
from diagnose import tensor,records,save
while not (R/'metrics/resume_hardware_retry.json').exists():time.sleep(10)
torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
folder=R/'profiling/components';folder.mkdir(exist_ok=True);x=tensor(records()[1][0]).cuda();allrows=[];counts=[]
with torch.no_grad():
 for name in ('F3','H5'):
  ck=R/f'artifacts/resume/{name}/model.pt';m,c=load(ck);m.cuda().eval();m.audit=False;path=folder/f'{name}.bin';encode(path,m,x,sha(ck))
  modules=['enc_dc','dec_dc','enc_switch.0','enc_switch.1','dec_switch.0','dec_switch.1','adapt_first','adapt','context','net','enc_cond','dec_cond','spatial','small_ha','small_hs','base.ga','base.gs','base.ha','base.hs']
  for label in modules:
   module=m.get_submodule(label);old=module.forward
   def wrap(*args,_old=old,_label=label,**kwargs):
    with torch.profiler.record_function('module/'+_label):return _old(*args,**kwargs)
   module.forward=wrap
  for module,prefix in ((m.base.gc,'main_entropy'),(m.base.eb,'hyper_entropy'),(m.small_eb,'small_hyper_entropy')):
   for method in ('build_indexes','compress','decompress'):
    if not hasattr(module,method):continue
    old=getattr(module,method)
    def wrap(*args,_old=old,_label=prefix+'/'+method,**kwargs):
     with torch.profiler.record_function('module/'+_label):return _old(*args,**kwargs)
    setattr(module,method,wrap)
  for phase in ('encode','decode'):
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,with_flops=True,profile_memory=True) as p:
    if phase=='encode':encode(path,m,x,sha(ck))
    else:decode(path,m,sha(ck))
    torch.cuda.synchronize()
   p.export_chrome_trace(str(folder/f'{name}_{phase}.json'))
   for e in p.key_averages():
    if e.key.startswith('module/'):allrows.append(dict(model=name,phase=phase,operator=e.key,calls=e.count,cpu_us=e.cpu_time_total,device_us=e.device_time_total,self_device_us=e.self_device_time_total,flops=e.flops,cpu_allocator_bytes=e.cpu_memory_usage,device_allocator_bytes=e.device_memory_usage))
   counts.append(dict(model=name,phase=phase,cuda_kernel_launches=sum(e.device_type==torch.autograd.DeviceType.CUDA and not any(w in e.name.lower() for w in ('memcpy','memset')) for e in p.events()),supported_operator_flops=sum(e.flops for e in p.key_averages()),scope='one 5-latent-slice sample, actual entropy and sync; inclusive module ranges may overlap; FLOPs supported operators only'))
  del m;torch.cuda.empty_cache()
save(folder/'operators.json',allrows);save(folder/'kernel_counts.json',counts);save(R/'metrics/resume_component_profile.json',dict(state='complete',models=['F3','H5'],phases=['encode','decode']));print('COMPONENT_PROFILE_COMPLETE',flush=True)
