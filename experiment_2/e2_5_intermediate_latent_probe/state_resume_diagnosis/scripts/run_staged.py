"""Smoke gate before all 18 development videos; no historical outputs overwritten."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
def main():
    (ROOT/'logs').mkdir(exist_ok=True);(ROOT/'results').mkdir(exist_ok=True)
    lock=(ROOT/'results/controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    commands=[('smoke',['run_diagnosis.py','--samples','sample_0000','--splits','10']),
              ('smoke_report',['summarize_diagnosis.py']),
              ('development',['run_diagnosis.py','--splits','10','8']),
              ('final_report',['summarize_diagnosis.py'])]
    for label,args in commands:
        (ROOT/'results/controller_status.json').write_text(json.dumps(dict(state='running',stage=label,time=time.time())))
        with (ROOT/'logs'/f'{label}.log').open('a') as log:
            code=subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/args[0]),*args[1:]],stdout=log,stderr=subprocess.STDOUT).returncode
        if code:
            (ROOT/'results/controller_status.json').write_text(json.dumps(dict(state='failed',stage=label,code=code,time=time.time())))
            raise SystemExit(code)
        print(label,'COMPLETE',flush=True)
    (ROOT/'results/controller_status.json').write_text(json.dumps(dict(state='complete',time=time.time())))

if __name__=='__main__':main()
