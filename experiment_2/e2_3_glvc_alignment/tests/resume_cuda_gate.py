import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,subprocess,struct
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'models'));sys.path.insert(0,str(R/'scripts'))
from resume_codec import load,encode,decode,sha
from diagnose import tensor,records,save

def strict():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
strict()
if len(sys.argv)>1 and sys.argv[1]=='child':
    ck,stream,out=sys.argv[2:];m,c=load(ck);m.cuda().eval();z,trace=decode(stream,m,sha(ck));torch.save(z.cpu(),out);save(out+'.json',trace)
else:
    ck=R/'artifacts/resume/R3_A/model.pt';folder=R/'artifacts/resume/cuda_gate';folder.mkdir(exist_ok=True);m,c=load(ck);m.cuda().eval();x=tensor(records()[1][0]).cuda();stats,z=encode(folder/'sequence.bin',m,x,sha(ck));torch.cuda.synchronize();env=dict(os.environ,CUDA_VISIBLE_DEVICES='1');subprocess.run([sys.executable,__file__,'child',str(ck),str(folder/'sequence.bin'),str(folder/'decoded.pt')],env=env,check=True);out=torch.load(folder/'decoded.pt',weights_only=True);tr=json.loads((folder/'decoded.pt.json').read_text());assert stats['trace']==tr;assert torch.equal(z.cpu(),out);save(R/'metrics/cuda_independent_gate.json',dict(pass_gate=True,encoder_gpu='A100 device 0',decoder_gpu='A100 device 1',tf32=False,independent_process=True,symbols_cdf_memory_exact=True,float_reconstruction_exact=True,cross_cpu_cuda_portability='not claimed; explicit backend ABI in CUDA stream header'));print('CUDA_INDEPENDENT_GATE_PASS',flush=True)
