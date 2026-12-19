"""Use installed matching profiler tools and expose venv CUDA shared libraries."""
import os,sys,time,json,subprocess,csv
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'profiling';sys.path.insert(0,str(R/'scripts'));from diagnose import save
while not (R/'metrics/resume_hem_profile.json').exists():time.sleep(10)
import torch
libs=[str(p) for p in Path(torch.__file__).resolve().parents[1].glob('nvidia/*/lib')];env=dict(os.environ,LD_LIBRARY_PATH=':'.join(libs+[os.environ.get('LD_LIBRARY_PATH','')]))
# Preserve the initial dependency failure and old importer output.
for name in ('ncu_raw.csv','ncu_stderr.txt','hardware_counter_status.json','nsys_capture.log'):
 p=P/name
 if p.exists():p.rename(P/('attempt1_'+name))
ncu='/usr/local/cuda-12.8/nsight-compute-2025.1.1/ncu';cmd=[ncu,'--target-processes','all','--nvtx','--nvtx-include','codec_encode/','--metrics','dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct','--csv','--log-file',str(P/'ncu_raw.csv'),sys.executable,str(R/'scripts/resume_profile.py'),'raw'];p=subprocess.run(cmd,capture_output=True,text=True,env=env);(P/'ncu_stderr.txt').write_text(p.stdout+p.stderr);raw=(P/'ncu_raw.csv').read_text() if (P/'ncu_raw.csv').exists() else '';lines=raw.splitlines();i=next((i for i,l in enumerate(lines) if 'Metric Name' in l),None);metrics=[]
if i is not None:
 for r in csv.DictReader(lines[i:]):
  if r.get('Metric Name') not in ('dram__bytes_read.sum','dram__bytes_write.sum'):continue
  try:metrics.append(dict(metric=r['Metric Name'],unit=r.get('Metric Unit'),value=float(r['Metric Value'].replace(',','')),kernel=r.get('Kernel Name')))
  except (KeyError,ValueError):pass
measured=p.returncode==0 and all(any(r['metric']==n for r in metrics) for n in ('dram__bytes_read.sum','dram__bytes_write.sum'))
hw=dict(command=cmd,returncode=p.returncode,measured=measured,sampled_dram_rows=len(metrics),shared_library_resolution='venv nvidia/*/lib; no privilege changes',note='Missing permissions or tool errors preserved. Logical tensor bytes are not HBM traffic.');save(P/'hardware_counter_status.json',hw)
if measured:save(P/'measured_dram_traffic.json',dict(kernel_measurements=metrics,read_bytes=sum(r['value'] for r in metrics if r['metric']=='dram__bytes_read.sum'),write_bytes=sum(r['value'] for r in metrics if r['metric']=='dram__bytes_write.sum'),scope='ncu instrumented codec_encode range; replay/cache conditions differ from steady-state'))
nsys='/usr/local/cuda-12.8/nsight-systems-2024.6.2/bin/nsys';cmd=[nsys,'profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--force-overwrite=true','-o',str(P/'nsys_codec_v2'),sys.executable,str(R/'scripts/resume_profile.py'),'raw'];p=subprocess.run(cmd,capture_output=True,text=True,env=env);(P/'nsys_capture.log').write_text(p.stdout+p.stderr);status=dict(command=cmd,returncode=p.returncode,trace_available=p.returncode==0 and (P/'nsys_codec_v2.nsys-rep').exists(),scope='global includes initialization; NVTX codec_encode isolates actual range',raw_qdstrm_from_old_tool_preserved=True)
if status['trace_available']:
 p=subprocess.run([nsys,'stats','--report','cuda_gpu_kern_sum,cuda_gpu_mem_size_sum','--format','csv',str(P/'nsys_codec_v2.nsys-rep')],capture_output=True,text=True,env=env);(P/'nsys_stats.csv').write_text(p.stdout);(P/'nsys_stats_stderr.txt').write_text(p.stderr);status['stats_returncode']=p.returncode
save(R/'metrics/resume_nsys.json',status);save(R/'metrics/resume_hardware_retry.json',dict(state='complete_available_measurements',hardware_counters=hw,nsys=status));print('HARDWARE_RETRY_COMPLETE',json.dumps(hw),json.dumps(status),flush=True)
