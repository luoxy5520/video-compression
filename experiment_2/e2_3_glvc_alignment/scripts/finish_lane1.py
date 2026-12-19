import time
from run_queue import R,run
while not (R/'metrics/lane1.json').exists():time.sleep(10)
for lam in (2,8):run('A0_random_l'+str(lam),'A0',lam=lam)
(R/'metrics/finish_lane1.json').write_text('{"state":"complete"}')
