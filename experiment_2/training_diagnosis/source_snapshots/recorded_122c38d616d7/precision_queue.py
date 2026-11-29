"""Native-VAE precision evaluation after GPU0 training; frozen source weights throughout."""
from pathlib import Path
import os,json,time,subprocess,datetime,fcntl,statistics
R=Path(__file__).resolve().parents[1];repo=R.parents[1];py=repo/'.venv/bin/python';env=dict(os.environ,CUDA_VISIBLE_DEVICES='0');state=R/'results/precision_queue.json'
def save(status,**extra):
    p=state.with_suffix('.tmp');p.write_text(json.dumps(dict(status=status,updated=datetime.datetime.now().astimezone().isoformat(),**extra),indent=2));p.replace(state)
def wait(path,target):
    deadline=time.monotonic()+24*3600
    while True:
        s=json.loads(path.read_text()) if path.exists() else {}
        if s.get('status')==target:return
        if s.get('status')=='FAILED':raise RuntimeError(str(path))
        if time.monotonic()>deadline:raise TimeoutError(str(path))
        save('WAITING_FOR_PREREQUISITE',path=str(path),target=target);time.sleep(30)
def run(script,*args,log):
    cmd=[str(py),str(R/'scripts'/script),*map(str,args)];save('RUNNING',command=cmd,log=log)
    with (R/'logs/precision_commands.jsonl').open('a') as f:f.write(json.dumps(dict(command=cmd,time=datetime.datetime.now().astimezone().isoformat()))+'\n')
    with (R/'logs'/log).open('a') as f:subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
    wait(R/'results/precision_probe/status.json','CPU_PREFLIGHT_COMPLETE_PIXEL_PENDING')
    wait(R/'results/strengthen_gpu0.json','TRAINING_AND_FULL_POOL_COMPLETE')
    names=[f'Q{tag}_{kind}' for tag in ('075','050','025') for kind in ('plain','norm')]
    with (R/'logs/gpu0_exclusive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        for name in names:run('evaluate_extensions.py','--lane','gpu0','--run',name+':P3','--output-name',name,log=name+'-pixel-evaluate.log')
    new=[]
    for name in names:
        rows=json.loads((R/'results/extension_evaluation'/name/'rows.json').read_text());assert len(rows)==18;new+=rows
    for tag in ('075','050','025'):
        plain={r['video']:r for r in new if r['method']==f'Q{tag}_plain_P3'};norm={r['video']:r for r in new if r['method']==f'Q{tag}_norm_P3'}
        for video in plain:
            for key in ('psnr_y','psnr_rgb','SSIM_RGB','latent_mse'):assert plain[video][key]==norm[video][key]
    wait(R/'results/strengthen_finalization.json','EXECUTION_COMPLETE_REVIEW_PENDING')
    previous=json.loads((R/'results/strengthen_comparison/rows.json').read_text());assert len(previous)==918
    rows=previous+new;assert len(rows)==1026 and len({(r['method'],r['video']) for r in rows})==1026
    out=R/'results/precision_comparison';out.mkdir(exist_ok=True);(out/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    run('summarize_pool.py','--input-dir',out,'--figure-prefix','precision_rd',log='precision-summary.log')
    (R/'logs/precision_hardware_before_profiles.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    for name in ('Q075_norm','Q050_norm','Q025_norm'):
        run('gpu_profile.py','--method','P3','--checkpoint',R/'checkpoints/extensions'/name/'P3.pt','--output-name',name,log=name+'-profile.log')
    summary=json.loads((out/'summary.json').read_text());coverage={r['method']:r for r in summary['coverage']};lines=['# Frozen-weight finite precision controls','','All new source neural tensors identical to P3_D42_1000;zero training updates. Steps0.075/0.05/0.025,canonical integer range+/-255. Plain and reference-normalized priors have exactly the same q and decoded latent within each step. Reference units are recorded in checkpoint config;updated decoder supplied. Not a claim of old decoder support for new normalized configs.','', '| Configuration | Mean Bytes | Mean PSNR-Y | Uniform matched-rate delta/dB | Support videos |','|---|---:|---:|---:|---:|']
    for r in summary['summary']:
        if r['method'].startswith('Q'):
            c=coverage[r['method']];lines.append(f"| {r['method']} | {r['mean_actual_bytes']:.1f} | {r['mean_psnr_y']:.4f} | {c['mean_matched_rate_delta_db']} | {c['matched_rate_videos']} |")
    lines+=['','All108 new configurations-video pairs actually encoded/decoded and frozen nativeVAE evaluated on all18 historical development videos. Normalized variants change probability/hyper units,not neural weights or within-step reconstruction. Complete main/hyper/header bytes included. Plain controls deliberately expose mismatched prior units;their poor rates do not establish superiority over a separately trained fine-precision prior. No extrapolation beyond measured Uniform/H264 support. Normalized operating points have1warmup+5formal GPU-start timings on2 representative videos;plain-control formal timing NOT RUN. Prior918 rows preserved,combined1026 rows. Independent validation/sealed test NOT RUN;figure/text review PENDING.']
    (R/'precision_report.md').write_text('\n'.join(lines)+'\n');save('EXECUTION_COMPLETE_REVIEW_PENDING',new_rows=108,total_rows=1026,report=str(R/'precision_report.md'))
except Exception as e:save('FAILED',error=repr(e));raise
