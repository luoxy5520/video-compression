"""Real streams + independent CPU decoding + full-resolution native-Wan pixel/perceptual metrics."""
import sys,json,time,subprocess,os,hashlib
from pathlib import Path
import torch,numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load as modern_load,encode as modern_encode,decode as modern_decode,sha
import legacy_bridge
from diagnose import tensor,save

def model(case):return modern_load(case['checkpoint'])[0] if case['family']=='modern' else legacy_bridge.load(case)
def pack(case,m,x,path):return modern_encode(path,m,x,sha(case['checkpoint'])) if case['family']=='modern' else legacy_bridge.encode(case,m,x,path)
def unpack(case,m,path):return modern_decode(path,m,sha(case['checkpoint'])) if case['family']=='modern' else legacy_bridge.decode(case,m,path)
def child(casefile,jobsfile):
    case=json.loads(Path(casefile).read_text());m=model(case)
    for job in json.loads(Path(jobsfile).read_text()):
        z,trace=unpack(case,m,job['stream']);torch.save(z,job['output']);save(job['trace'],trace)

def quality(ref,im,lp,di):
    from pytorch_msssim import ssim
    from pixels import yuv
    assert ref.shape==im.shape and ref.shape[1:]==(480,832,3)
    # Shared historical limited BT709 quality convention, full source resolution.
    t=len(ref);ar=np.frombuffer(yuv(ref),dtype=np.uint8).reshape(t,-1)[:,:480*832].astype(np.float64);br=np.frombuffer(yuv(im),dtype=np.uint8).reshape(t,-1)[:,:480*832].astype(np.float64);ym=((ar-br)**2).mean(1);rm=((ref.astype(np.float64)-im.astype(np.float64))**2).mean((1,2,3));ps=lambda v:float(10*np.log10(255**2/max(float(v),1e-30)))
    a=torch.from_numpy(ref.copy()).permute(0,3,1,2).cuda().float()/255;b=torch.from_numpy(im.copy()).permute(0,3,1,2).cuda().float()/255
    ss=ssim(a,b,data_range=1.).item();ls=[];ds=[]
    for start in range(0,t,8):
        x=a[start:start+8];y=b[start:start+8];ls.extend(lp(x*2-1,y*2-1).flatten().cpu().tolist());ds.extend(di(x,y).flatten().cpu().tolist())
    temporal=((b[1:]-b[:-1])-(a[1:]-a[:-1])).square().mean().item();return dict(psnr_y=ps(ym.mean()),psnr_rgb=ps(rm.mean()),ssim=ss,lpips_alex=float(np.mean(ls)),dists=float(np.mean(ds)),temporal_mse=temporal,per_frame_psnr_y=[ps(x) for x in ym],last_minus_first_psnr_y=ps(ym[-1])-ps(ym[0]))

def worker(lane):
    os.environ['TORCH_HOME']=str(R/'artifacts/perceptual_weights');catalog=R/'metrics/test_catalog.json'
    while not catalog.exists() or not all((R/f'metrics/heldout_generation{i}.json').exists() for i in (0,1)):time.sleep(10)
    cases=json.loads(catalog.read_text())['cases'];generated=sum([json.loads((R/f'metrics/heldout_lane{i}.json').read_text()) for i in (0,1)],[]);data=sorted([x for x in generated if x['role']=='independent_test'],key=lambda x:x['index']);assert len(data)==32 and len({r['sha256'] for r in data})==32
    from pixels import vae,rgb,decode as vae_decode
    import lpips
    from DISTS_pytorch import DISTS
    v=vae();lp=lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False);di=DISTS().cuda().eval().requires_grad_(False);refroot=R/'artifacts/resume/test_reference';refroot.mkdir(exist_ok=True);refs={};metrics=R/'metrics/independent';metrics.mkdir(exist_ok=True)
    @torch.no_grad()
    def reference(r):
        if r['index'] not in refs:
            p=refroot/f'sample{r["index"]:02d}.npy'
            if p.exists():refs[r['index']]=np.load(p)
            else:
                a=rgb(vae_decode(v,tensor(r)));tmp=refroot/f'lane{lane}_sample{r["index"]:02d}.npy';np.save(tmp,a);tmp.replace(p);refs[r['index']]=a
        return refs[r['index']]
    with torch.no_grad():
        for ci,case in enumerate(cases):
            if ci%2!=lane:continue
            label=case['model']+'_q'+str(case['point']);result=metrics/(label+'.json')
            if result.exists() and len(json.loads(result.read_text()))==32:continue
            key=(case['family'],case['point'],case['checkpoint_sha256']);prior=next((c for c in cases[:ci] if (c['family'],c['point'],c['checkpoint_sha256'])==key),None)
            if prior is not None:
                reference_case=prior['model']+'_q'+str(prior['point']);source=metrics/(reference_case+'.json')
                while not source.exists() or len(json.loads(source.read_text()))!=32:time.sleep(5)
                reused=[dict(r,model=case['model'],equivalent_case=reference_case) for r in json.loads(source.read_text())];save(result,reused);print('REUSED_EQUIVALENT_CASE',label,reference_case,flush=True);continue
            leaf=R/'artifacts/resume/independent'/label;leaf.mkdir(parents=True,exist_ok=True);save(leaf/'case.json',case);m=model(case);jobs=[];encoded=[]
            for r in data:
                out=leaf/f'sample{r["index"]:02d}';out.mkdir(exist_ok=True);start=time.perf_counter();stats,expected=pack(case,m,tensor(r),out/'sequence.bin');seconds=time.perf_counter()-start;torch.save(expected,out/'encoder.pt');trace=stats.pop('trace');save(out/'encoder_trace.json',trace);jobs.append(dict(stream=str(out/'sequence.bin'),output=str(out/'decoded.pt'),trace=str(out/'decoder_trace.json')));encoded.append((r,out,stats,seconds))
            save(leaf/'jobs.json',jobs);subprocess.run([sys.executable,__file__,'decode',str(leaf/'case.json'),str(leaf/'jobs.json')],check=True);rows=[]
            for r,out,stats,seconds in encoded:
                z=torch.load(out/'decoded.pt',weights_only=True);expected=torch.load(out/'encoder.pt',weights_only=True);assert torch.allclose(z,expected,atol=2e-6,rtol=0);assert json.loads((out/'encoder_trace.json').read_text())==json.loads((out/'decoder_trace.json').read_text());image=rgb(vae_decode(v,z));ref=reference(r);q=quality(ref,image,lp,di);frames=len(ref);row=dict(model=case['model'],point=case['point'],video=r['index'],category=r['category'],**stats,**q,latent_mse=(z-tensor(r)).square().mean().item(),pixel_bpp=8*stats['actual_bytes']/(frames*480*832),bitrate_kbps=8*stats['actual_bytes']/1000/(frames/16),independent_process=True,entropy_trace_equal=True,encode_with_validation_seconds=seconds,checkpoint_sha256=case['checkpoint_sha256']);rows.append(row);save(result,rows)
            print('INDEPENDENT_CASE_COMPLETE',label,len(rows),flush=True);del m
        # Seven common, wide QP points; every stream independently decoded by ffmpeg.
        for qi,qp in enumerate(json.loads((R/'metrics/final_model_selection.json').read_text())['test_protocol']['h264_qp']):
            if qi%2!=lane:continue
            result=metrics/f'H264_q{qp}.json'
            if result.exists() and len(json.loads(result.read_text()))==32:continue
            rows=[];folder=R/f'artifacts/resume/h264_test/qp{qp}';folder.mkdir(parents=True,exist_ok=True)
            for r in data:
                ref=reference(r);path=folder/f'sample{r["index"]:02d}.mp4';args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','832x480','-r','16','-i','pipe:0','-an','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709','-c:v','libx264','-preset','medium','-qp',str(qp),'-threads','4','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',str(path)];start=time.perf_counter();subprocess.run(args,input=ref.tobytes(),check=True);enc=time.perf_counter()-start
                raw=subprocess.check_output(['ffmpeg','-v','error','-threads','4','-i',str(path),'-vf','scale=in_range=limited:out_range=full:in_color_matrix=bt709','-pix_fmt','rgb24','-f','rawvideo','pipe:1']);image=np.frombuffer(raw,dtype=np.uint8).reshape(ref.shape);q=quality(ref,image,lp,di);size=path.stat().st_size;rows.append(dict(model='H264',point=qp,video=r['index'],category=r['category'],actual_bytes=size,main_bytes=None,hyper_bytes=0,metadata_bytes=None,**q,pixel_bpp=8*size/(len(ref)*480*832),bitrate_kbps=8*size/1000/(len(ref)/16),independent_process=True,container_breakdown='total MP4 bytes; main and container headers not separately demultiplexed',rgb_to_bitstream_seconds=enc,source_vae_seconds_not_in_this_timer=True));save(result,rows)
            print('H264_CASE_COMPLETE',qp,flush=True)
    save(R/f'metrics/independent_worker{lane}.json',dict(state='complete'))
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='decode':child(*sys.argv[2:])
    else:worker(int(sys.argv[1]))
