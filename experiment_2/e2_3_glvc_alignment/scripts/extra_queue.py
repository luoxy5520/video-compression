import sys,time
from pathlib import Path
from run_queue import run,R
# Launched only after lane0 marker; do not overlap two training lanes on one GPU.
while not (R/'metrics/lane0.json').exists():time.sleep(10)
run('A6_random_l16','A6')
for lam in (1,4,64,256):run('A3_random_l'+str(lam),'A3',lam=lam)
run('A0_10k_l16','A0',steps=10000)
run('A3_10k_l16','A3',steps=10000)
(R/'metrics/extra.json').write_text('{"state":"complete"}')
