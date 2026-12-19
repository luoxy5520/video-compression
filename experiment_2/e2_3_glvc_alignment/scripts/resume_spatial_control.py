import time
from resume_queue import R,run,wait,save
wait('M5')
try:
    run('H5_noSpatial','H5_noSpatial',steps=5000,stage='B',init='M5',bptt=5,lr=.0001)
    save('resume_spatial_control.json',state='complete',criterion='same M5 initialization, same 8-channel hyper, same 5k joint budget as H5; only spatial use differs')
except Exception as e:save('resume_spatial_control.json',state='failed',error=str(e));raise
