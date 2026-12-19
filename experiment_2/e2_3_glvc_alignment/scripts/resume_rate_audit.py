import sys,json,struct,hashlib
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'));from resume_codec import load;from diagnose import save
rows=[];torch.set_num_threads(4)
with torch.no_grad():
 for name in ('R0','R3_A','R4_A','R5_A','R4_noise','H4','H5','H5_noSpatial'):
  folder=R/f'artifacts/resume/{name}';m,c=load(folder/'model.pt');ev=json.loads((folder/'evaluation.json').read_text());eh=0.;am=ah=em=0.
  for i,r in enumerate(ev):
   b=(folder/f'dev{i:02d}/sequence.bin').read_bytes();n=struct.unpack('<I',b[4:8])[0];h=json.loads(b[8:8+n]);body=b[8+n:];assert hashlib.sha256(body).hexdigest()==h['checksum'];off=0
   for f in h['frames']:
    lengths=f['lengths'];off+=sum(lengths[:-1]);size=lengths[-1]
    if size:
     eb=m.hyper_modules()[2];zh=eb.decompress([body[off:off+size]],f['zshape']);p=eb._likelihood(zh.permute(1,0,2,3).reshape(eb.channels,1,-1))[0];eh+=-p.clamp_min(1e-9).log2().sum().item()
    off+=size
   assert off==len(body);am+=8*r['main_bytes'];ah+=8*r['hyper_bytes'];em+=r['estimated_main_bits']
  rows.append(dict(model=name,videos=len(ev),estimated_main_bits=em,actual_main_bits=am,estimated_hyper_bits=eh,actual_hyper_bits=ah,main_estimate_gap_percent=100*(em/am-1),hyper_estimate_gap_percent=100*(eh/ah-1) if ah else None,scope='continuous likelihood estimate vs actual rANS payload; metadata is additional exact file bytes'))
save(R/'metrics/estimated_actual_rate_audit.json',rows)
