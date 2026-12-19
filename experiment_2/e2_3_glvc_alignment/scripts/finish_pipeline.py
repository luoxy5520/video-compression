import json,time,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];status=R/'metrics/finish_pipeline.json'
def save(state):status.write_text(json.dumps(dict(state=state,time=time.time())))
try:
    save('waiting_for_10k_training')
    while not (R/'metrics/extra.json').exists():time.sleep(10)
    for script in ('scripts/pixel_eval.py','tests/symbol_audit.py','tests/module_diagnostics.py','scripts/summarize.py','scripts/compare_rd.py','scripts/diagnostic_figures.py','scripts/archive_metadata.py','scripts/finalize_report.py'):
        save(script);subprocess.run([sys.executable,str(R/script)],check=True)
    save('complete_current_scope')
except Exception as e:save('failed: '+str(e));raise
