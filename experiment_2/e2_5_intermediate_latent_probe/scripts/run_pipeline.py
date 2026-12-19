"""Sequential, resumable quick-screen pipeline; failures are never marked complete."""
import fcntl
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--all-development',action='store_true');args=parser.parse_args()
    (ROOT/'logs').mkdir(exist_ok=True)
    lock=(ROOT/'logs/pipeline.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.chdir(ROOT)
    metadata=dict(start=time.strftime('%Y-%m-%dT%H:%M:%S%z'),python=sys.version,platform=platform.platform(),
                  scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'scripts').glob('*.py')},
                  scope=('18' if args.all_development else 'six')+' historical development samples; sealed test excluded')
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/run_metadata.json').write_text(json.dumps(metadata,indent=2))
    for name in ('p0_export_trajectory','p2_rate_probe','p1_analyze_curves','p3_skip_benchmark','p4_split_refine','summarize'):
        if name != 'p0_export_trajectory':
            gates=json.loads((ROOT/'results/gate0_repro.json').read_text())
            if len(gates)!=(18 if args.all_development else 6) or any(g['max_abs']>1e-4 for g in gates):
                raise RuntimeError('reproduction gate not satisfied')
        status=dict(stage=name,state='running',time=time.time())
        (ROOT/'results/STATUS.json').write_text(json.dumps(status))
        print(name,'START',flush=True)
        with (ROOT/'logs'/f'{name}.log').open('a') as log:
            command=[sys.executable,'-u',str(ROOT/'scripts'/f'{name}.py')]
            if name=='p0_export_trajectory' and args.all_development:command.append('--all-development')
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',returncode=result.returncode)
            (ROOT/'results/STATUS.json').write_text(json.dumps(status));sys.exit(result.returncode)
        print(name,'COMPLETE',flush=True)
    (ROOT/'results/STATUS.json').write_text(json.dumps(dict(state='development_complete' if args.all_development else 'quick_screen_complete',time=time.time())))

if __name__=='__main__':main()
