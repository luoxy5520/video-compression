import sys,time,json
from pathlib import Path
from resume_queue import R,run,wait,save
if __name__=='__main__':
    lane=int(sys.argv[1]);marker=f'resume_mechanism_lane{lane}.json'
    try:
        while not (R/f'metrics/resume_lane{lane}.json').exists():time.sleep(10)
        if json.loads((R/f'metrics/resume_lane{lane}.json').read_text())['state']!='complete':raise RuntimeError('probability queue failed')
        if lane==0:
            run('U1','U1',steps=2000,stage='B',init='R1_A',lr=.0001)
            run('U2','U2',steps=2000,stage='B',init='R1_A',lr=.0001)
            run('U3','U3',steps=2000,stage='B',init='R3_A',lr=.0001)
            run('U4','U4',steps=2000,stage='B',init='R3_A',lr=.0001)
            wait('R4_A');run('H3','H3',init='R1_A');run('H4','H4',init='R4_A')
        else:
            run('M2','M2',steps=5000,init='R3_A',bptt=2)
            for window in (1,2,5):run(f'M4_bptt{window}','M4',steps=5000,init='R3_A',bptt=window)
            run('M4_long','M4',steps=10000,init='M4_bptt5',bptt=5,lr=.0003)
            run('M5','M5',steps=5000,stage='B',init='M4_long',bptt=5,lr=.0001)
            run('H5','H5',steps=5000,stage='B',init='M5',bptt=5,lr=.0001)
        save(marker,state='complete')
    except Exception as e:save(marker,state='failed',error=str(e));raise
