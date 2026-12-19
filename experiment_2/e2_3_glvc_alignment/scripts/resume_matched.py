import json,time
from resume_queue import R,run,save
while not (R/'metrics/resume_mechanism_lane0.json').exists():time.sleep(10)
assert json.loads((R/'metrics/resume_mechanism_lane0.json').read_text())['state']=='complete'
try:
    run('R3_matched','R3',steps=5000,init='R3_A')
    run('R3_long','R3',steps=10000,init='R3_matched',lr=.0003)
    run('H2_matched','R4',steps=5000,init='R4_A')
    save('resume_matched.json',state='complete')
except Exception as e:save('resume_matched.json',state='failed',error=str(e));raise
