import time,json
from resume_queue import R,run,save
while not (R/'metrics/resume_lane0.json').exists():time.sleep(10)
assert json.loads((R/'metrics/resume_lane0.json').read_text())['state']=='complete'
try:
    run('R4_noise','R4',steps=5000,init='R3_A')
    save('resume_hyper_control.json',state='complete')
except Exception as e:save('resume_hyper_control.json',state='failed',error=str(e));raise
