import sys,time,json,subprocess,shutil,csv,io
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));from diagnose import save
while not (R/'metrics/resume_profiling.json').exists():time.sleep(20)
out=R/'profiling';status=dict(trace_available=False)
if shutil.which('nsys'):
 cmd=['nsys','profile','--trace=cuda,nvtx,osrt','--force-overwrite=true','-o',str(out/'nsys_codec'),sys.executable,str(R/'scripts/resume_profile.py'),'raw'];p=subprocess.run(cmd,capture_output=True,text=True);(out/'nsys_capture.log').write_text(p.stdout+p.stderr);status=dict(command=cmd,returncode=p.returncode,trace_available=p.returncode==0 and (out/'nsys_codec.nsys-rep').exists(),scope='raw process with codec_encode NVTX range; global stats also include initialization')
 if status['trace_available']:
  p=subprocess.run(['nsys','stats','--report','cuda_gpu_kern_sum,cuda_gpu_mem_size_sum','--format','csv',str(out/'nsys_codec.nsys-rep')],capture_output=True,text=True);(out/'nsys_stats.csv').write_text(p.stdout);(out/'nsys_stats_stderr.txt').write_text(p.stderr)
# Do not treat a successful process with no sampled metrics as measured traffic.
hp=out/'hardware_counter_status.json';hw=json.loads(hp.read_text());raw=out/'ncu_raw.csv';text=raw.read_text() if raw.exists() else '';hw['measured']=hw.get('returncode')==0 and 'dram__bytes_read.sum' in text;save(hp,hw)
if hw['measured']:
 lines=text.splitlines();start=next((i for i,l in enumerate(lines) if 'Metric Name' in l),None);metric=[]
 if start is not None:
  for row in csv.DictReader(lines[start:]):
   name=row.get('Metric Name','')
   if name.startswith('dram__bytes_'):
    try:metric.append(dict(metric=name,unit=row.get('Metric Unit'),value=float(row['Metric Value'].replace(',','')),kernel=row.get('Kernel Name')))
    except (KeyError,ValueError):pass
 save(out/'measured_dram_traffic.json',dict(kernel_measurements=metric,read_bytes=sum(r['value'] for r in metric if r['metric']=='dram__bytes_read.sum'),write_bytes=sum(r['value'] for r in metric if r['metric']=='dram__bytes_write.sum'),scope='ncu instrumented codec_encode range; replay/cache conditions differ from uninstrumented steady state'))
save(R/'metrics/resume_nsys.json',status);print('NSYS_CAPTURE_FINISHED',status,flush=True)
