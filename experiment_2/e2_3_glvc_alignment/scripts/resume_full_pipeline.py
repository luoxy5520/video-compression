import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,time,json,ast,subprocess
from pathlib import Path
import torch,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,decode,sha
from diagnose import save
while not (R/'metrics/resume_profiling.json').exists() or not (R/'metrics/resume_nsys.json').exists():time.sleep(20)
torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
sys.path.insert(0,str(Path.home()/'Wan2.1'));import wan
from wan.configs import WAN_CONFIGS
import wan.modules.model as wm
# Reuse the exact SDPA adapter used for the independent generation.
tree=ast.parse((R/'scripts/resume_generate_test.py').read_text());node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='sdpa');scope=dict(torch=torch,F=torch.nn.functional);exec(compile(ast.Module(body=[node],type_ignores=[]),'shared_sdpa_adapter','exec'),scope);wm.flash_attention=scope['sdpa']
ck=json.loads((R/'metrics/final_model_selection.json').read_text())['selected']['checkpoint'];m,c=load(ck);m.cuda().eval();m.audit=False;pipe=wan.WanT2V(config=WAN_CONFIGS['t2v-1.3B'],checkpoint_dir='/mnt/data_hdd/models/Wan2.1-T2V-1.3B',device_id=0,rank=0,t5_cpu=False);_native=pipe.vae.decode
def native(zs):
 previous=torch.backends.cudnn.allow_tf32;torch.backends.cudnn.allow_tf32=True
 try:return _native(zs)
 finally:torch.backends.cudnn.allow_tf32=previous
from pixels import rgb,quality
folder=R/'profiling/full_pipeline';folder.mkdir(parents=True,exist_ok=True);data=sum([json.loads((R/f'metrics/heldout_lane{i}.json').read_text()) for i in (0,1)],[]);data={r['index']:r for r in data};pipe.vae.decode=lambda zs:zs
with torch.no_grad():pipe.generate(data[0]['prompt'],size=(832,480),frame_num=17,sampling_steps=2,shift=5.,guide_scale=5.,seed=2026120999,offload_model=False)
rows=[]
with torch.no_grad():
 for index in (0,6,22):
  r=data[index];fq=json.loads((R/'metrics/independent/Final_q1.0.json').read_text());target=next(x['psnr_y'] for x in fq if x['video']==index);options=[]
  for p in (R/'metrics/independent').glob('H264_q*.json'):
   for x in json.loads(p.read_text()):
    if x['video']==index:options.append((abs(x['psnr_y']-target),x['point']))
  gap,qp=min(options);holder={};elapsed={};component={};latents={};path=folder/f'lc_{index}.bin';hpath=folder/f'h264_{index}.mp4'
  for variant in (('latent','h264') if index!=6 else ('h264','latent')):
   def hook(zs):
    torch.cuda.synchronize();t=time.perf_counter();holder['latent']=zs[0].detach()
    if variant=='latent':
     with torch.autocast('cuda',enabled=False):encode(path,m,zs[0].permute(1,0,2,3).contiguous().float(),sha(ck))
     result=zs
    else:
     result=native(zs);image=rgb(result[0]);holder['reference']=image;args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','832x480','-r','16','-i','pipe:0','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709','-c:v','libx264','-preset','medium','-qp',str(qp),'-threads','4','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',str(hpath)];subprocess.run(args,input=image.tobytes(),check=True)
    torch.cuda.synchronize();component[variant]=time.perf_counter()-t;return result
   pipe.vae.decode=hook;torch.cuda.synchronize();start=time.perf_counter();generated=pipe.generate(r['prompt'],size=(832,480),frame_num=17,sampling_steps=50,shift=5.,guide_scale=5.,seed=r['seed'],offload_model=False);torch.cuda.synchronize();elapsed[variant]=time.perf_counter()-start;latents[variant]=holder['latent'].cpu();torch.save(latents[variant],folder/f'latent_{index}_{variant}.pt');save(folder/f'timing_{index}_{variant}.json',dict(video=index,variant=variant,complete_seconds=elapsed[variant],output_segment_seconds=component[variant],actual_measured=True));del generated
  same=torch.equal(latents['latent'],latents['h264']);delta=(latents['latent']-latents['h264']).abs().max().item();assert torch.allclose(latents['latent'],latents['h264'],atol=1e-5,rtol=0),delta
  decoded,_=decode(path,m,sha(ck));rec=rgb(native([decoded.permute(1,0,2,3)])[0]);lcq=quality(holder['reference'],rec);raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(hpath),'-vf','scale=in_range=limited:out_range=full:in_color_matrix=bt709','-pix_fmt','rgb24','-f','rawvideo','pipe:1']);himage=np.frombuffer(raw,dtype=np.uint8).reshape(holder['reference'].shape);hq=quality(holder['reference'],himage);row=dict(video=index,category=r['category'],h264_qp=qp,latent_complete_generation_to_bitstream_seconds=elapsed['latent'],h264_complete_generation_to_bitstream_seconds=elapsed['h264'],latent_output_segment_seconds=component['latent'],h264_output_segment_seconds=component['h264'],same_source_latent_exact=same,source_latent_max_difference=delta,latent_psnr_y=lcq['psnr_y'],h264_psnr_y=hq['psnr_y'],quality_gap_dB=hq['psnr_y']-lcq['psnr_y'],matched_quality_within_half_dB=bool(abs(hq['psnr_y']-lcq['psnr_y'])<=.5),vae_cudnn_tf32=True,codec_cudnn_tf32=False,method='actual continuous paired prompt/seed sampling, 50 steps; alternating path order; warm model; CLI H264 startup included');rows.append(row);save(R/'metrics/full_generation_pipeline.json',rows);print('FULL_PIPELINE',index,elapsed,flush=True)
save(R/'metrics/resume_full_pipeline.json',dict(state='complete',independent_video_count=3,continuous_measurement=True,all_same_source_latent=True))
