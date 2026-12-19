"""Wait for the quick screen, preserve its report, then confirm on all 18."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    while True:
        status=json.loads((ROOT/'results/STATUS.json').read_text())
        if status['state']=='failed':raise RuntimeError('quick-screen stage failed; confirmation not started')
        if status['state']=='quick_screen_complete':break
        time.sleep(30)
    quick=ROOT/'results/quick_screen_snapshot';quick.mkdir(exist_ok=True)
    for p in (ROOT/'results').glob('*'):
        if p.is_file() and p.suffix in ('.json','.csv'):shutil.copy2(p,quick/p.name)
    shutil.copy2(ROOT/'REPORT_zh.md',quick/'REPORT_zh.md')
    rates=json.loads((ROOT/'results/p2_paired_ratios.json').read_text())
    if not any(r['method'] in ('INT4_none','INT5_none') and r['k'] in (8,10,12) and r['mean_ci95'][0]<=.85 for r in rates):
        print('No clear compression benefit; retain quick-screen results without expansion',flush=True);return
    subprocess.run([sys.executable,'-u',str(ROOT/'scripts/run_pipeline.py'),'--all-development'],check=True)

if __name__=='__main__':main()
