import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,time,json,subprocess,shutil,functools
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,decode,sha
from diagnose import records,tensor,save

def strict():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
def timed(f):
    torch.cuda.synchronize();t=time.perf_counter();out=f();torch.cuda.synchronize();return time.perf_counter()-t,out
strict()
if len(sys.argv)>1 and sys.argv[1]=='decode':
    m,c=load(sys.argv[2]);m.cuda();z,tr=decode(sys.argv[3],m,sha(sys.argv[2]));torch.save(dict(rec=z.cpu(),trace=tr),sys.argv[4]);sys.exit()
if len(sys.argv)>1 and sys.argv[1]=='raw':
    ck=json.loads((R/'metrics/final_model_selection.json').read_text())['selected']['checkpoint'];m,c=load(ck);m.cuda().eval();m.audit=False;x=tensor(records()[1][0]).cuda();torch.cuda.nvtx.range_push('codec_encode');encode(R/'profiling/raw.bin',m,x,sha(ck));torch.cuda.synchronize();torch.cuda.nvtx.range_pop();sys.exit()
while not all((R/f'metrics/independent_worker{i}.json').exists() for i in (0,1)) or not (R/'metrics/resume_long_test.json').exists():time.sleep(20)
out=R/'profiling';out.mkdir(exist_ok=True);ck=json.loads((R/'metrics/final_model_selection.json').read_text())['selected']['checkpoint'];m,c=load(ck);m.cuda().eval();xs=[tensor(r).cuda() for r in records()[1][:3]]
with torch.no_grad():
    stats,z=encode(out/'validation.bin',m,xs[0],sha(ck));subprocess.run([sys.executable,__file__,'decode',ck,str(out/'validation.bin'),str(out/'independent.pt')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'),check=True);external=torch.load(out/'independent.pt',weights_only=True);assert stats['trace']==external['trace'] and torch.equal(z.cpu(),external['rec']);save(out/'cuda_final_gate.json',dict(independent=True,symbols_cdf_memory_exact=True,float_exact=True))
    m.audit=False
    from pixels import vae,rgb,decode as _vae_decode
    def vae_decode(v,x):
        previous=torch.backends.cudnn.allow_tf32;torch.backends.cudnn.allow_tf32=True
        try:return _vae_decode(v,x)
        finally:torch.backends.cudnn.allow_tf32=previous
    v=vae();rows=[]
    for i,x in enumerate(xs):
        encode(out/'warmup.bin',m,x,sha(ck));vae_decode(v,x)
        for repeat in range(5):
            enc,(st,rec)=timed(lambda:encode(out/'timed.bin',m,x,sha(ck)));dec,(lat,tr)=timed(lambda:decode(out/'timed.bin',m,sha(ck)));receive,_=timed(lambda:vae_decode(v,lat));vd,ref=timed(lambda:rgb(vae_decode(v,x)));args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','832x480','-r','16','-i','pipe:0','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709','-c:v','libx264','-preset','medium','-qp','36','-threads','4','-pix_fmt','yuv420p',str(out/'h264.mp4')];start=time.perf_counter();subprocess.run(args,input=ref.tobytes(),check=True);h264=time.perf_counter()-start;rows.append(dict(video=i,repeat=repeat,latent_encode_seconds=enc,latent_decode_seconds=dec,receiver_vae_seconds=receive,source_vae_rgb_transfer_seconds=vd,h264_encode_cli_seconds=h264,h264_source_total_seconds=vd+h264,latent_source_total_seconds=enc,audit_excluded=True,codec_cudnn_tf32=False,vae_cudnn_tf32=True,vae_dtype="float32 native Wan; cudnn default TF32 enabled"));save(out/'pipeline_timings.json',rows)
    # Method scopes retain CPU entropy work, CUDA kernels, copies and synchronization.
    for name in ('analysis','synthesis','ctx','update_state','prior','spatial_prior'):
        original=getattr(m,name)
        def wrap(*a,_f=original,_name=name,**kw):
            with torch.profiler.record_function('codec/'+_name):return _f(*a,**kw)
        setattr(m,name,wrap)
    for module,prefix in ((m.base.gc,'main_entropy'),(m.base.eb,'hyper_entropy'),(m.small_eb,'small_hyper_entropy')):
        for name in ('compress','decompress','build_indexes'):
            if not hasattr(module,name):continue
            original=getattr(module,name)
            def wrap(*a,_f=original,_name=prefix+'/'+name,**kw):
                with torch.profiler.record_function(_name):return _f(*a,**kw)
            setattr(module,name,wrap)
    torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True,with_flops=True) as prof:encode(out/'profile.bin',m,xs[0],sha(ck));torch.cuda.synchronize()
    prof.export_chrome_trace(str(out/'torch_trace.json'));events=[]
    for e in prof.key_averages(group_by_input_shape=True):events.append(dict(operator=e.key,count=e.count,cpu_us=e.cpu_time_total,device_us=e.device_time_total,self_device_us=e.self_device_time_total,flops=e.flops,input_shapes=e.input_shapes,cpu_allocator_bytes=e.cpu_memory_usage,device_allocator_bytes=e.device_memory_usage))
    save(out/'operator_breakdown.json',events);_,_,info=m(xs[0]);state=info['state'];seen=set();tensors=[]
    for name,t in state.items():
        if not torch.is_tensor(t):continue
        ptr=t.untyped_storage().data_ptr();unique=ptr not in seen;seen.add(ptr);tensors.append(dict(name=name,shape=list(t.shape),dtype=str(t.dtype),tensor_bytes=t.numel()*t.element_size(),unique_storage=unique,storage_bytes=t.untyped_storage().nbytes()))
    save(out/'memory_traffic.json',dict(state_tensors=tensors,unique_state_storage_bytes=sum(t['storage_bytes'] for t in tensors if t['unique_storage']),peak_cuda_allocator_bytes=torch.cuda.max_memory_allocated(),hbm_measured_bytes=None,note='Tensor sizes and allocator peaks are not measured HBM traffic; hardware-counter result is separate.'))
# Probe actual hardware counters; preserve permissions/tool errors instead of substituting theoretical traffic.
if shutil.which('ncu'):
    cmd=['ncu','--target-processes','all','--nvtx','--nvtx-include','codec_encode/','--metrics','dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct','--csv','--log-file',str(out/'ncu_raw.csv'),sys.executable,__file__,'raw'];p=subprocess.run(cmd,capture_output=True,text=True);(out/'ncu_stderr.txt').write_text(p.stderr+p.stdout);save(out/'hardware_counter_status.json',dict(command=cmd,returncode=p.returncode,measured=p.returncode==0 and (out/'ncu_raw.csv').exists() and 'dram__bytes_read.sum' in (out/'ncu_raw.csv').read_text(),note='Only raw hardware counters count as measured DRAM/HBM; see ncu_raw.csv and stderr.'))
else:save(out/'hardware_counter_status.json',dict(measured=False,reason='ncu not installed'))
save(R/'metrics/resume_profiling.json',dict(state='complete_available_measurements',hardware_counters=json.loads((out/'hardware_counter_status.json').read_text())));print('PROFILING_COMPLETE',flush=True)
