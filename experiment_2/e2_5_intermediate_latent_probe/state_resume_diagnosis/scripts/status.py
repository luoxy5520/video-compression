"""Dependency-free progress inspection; does not initialize CUDA or models."""
from collections import Counter
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'results'
markers=list((root/'samples').glob('*/k*/complete.json'))
counts=Counter(p.parent.parent.name for p in markers)
arms=list((root/'samples').glob('*/k*/true_*.json'))+list((root/'samples').glob('*/k*/sync_*.json'))
status=json.loads((root/'STATUS.json').read_text()) if (root/'STATUS.json').exists() else {}
controller=json.loads((root/'controller_status.json').read_text()) if (root/'controller_status.json').exists() else {}
print(json.dumps(dict(state=controller.get('state'),stage=controller.get('stage'),active_sample=status.get('sample'),
                      complete_samples=sum(v==2 for v in counts.values()),complete_blocks=len(markers),arms=len(arms),
                      exact_replay=sum(json.loads(p.read_text())['original_state_history_gate'] for p in markers))))
