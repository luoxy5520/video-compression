"""Capture before update k; replay solver state without changing upstream Wan."""
import copy
import sys
from pathlib import Path
import torch

DIAG = Path(__file__).resolve().parents[1]
E25 = DIAG.parent
sys.path.insert(0, str(E25/'scripts'))
from probe_runtime import Engine, scheduler

FIELDS = ('model_outputs', 'timestep_list', 'last_sample', 'lower_order_nums',
          'this_order', '_step_index', '_begin_index', 'num_inference_steps',
          'sigmas', 'timesteps')

def move(value, device):
    if isinstance(value, torch.Tensor): return value.detach().clone().to(device)
    if isinstance(value, list): return [move(v,device) for v in value]
    if isinstance(value, tuple): return tuple(move(v,device) for v in value)
    if isinstance(value, dict): return {k:move(v,device) for k,v in value.items()}
    return copy.deepcopy(value)

def snapshot(s):
    assert s.solver_p is None, 'external predictor history is not supported'
    return {name:move(getattr(s,name),'cpu') for name in FIELDS}

def predict(engine, z, t):
    c = engine.pipe.model([z[0]], t=t[None], context=engine.c, seq_len=7800)[0]
    u = engine.pipe.model([z[0]], t=t[None], context=engine.u, seq_len=7800)[0]
    return (u+6*(c-u))[None]

@torch.no_grad()
def capture(engine, seed, split_steps):
    s = scheduler(20)
    gen = torch.Generator(device='cuda').manual_seed(seed)
    noise = torch.randn((16,5,60,104),device='cuda',dtype=torch.float32,generator=gen)[None]
    z = noise.clone(); captures = {}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i,t in enumerate(s.timesteps):
            v = predict(engine,z,t)
            if i+1 in split_steps:
                sigma = float(s.sigmas[i])
                captures[i+1] = dict(z=z.detach().cpu(), xhat=(z-sigma*v).detach().cpu(),
                                    noise=noise.detach().cpu(), sigma=sigma,
                                    history=snapshot(s), rng_state=gen.get_state())
            z = s.step(v,t,z,return_dict=False,generator=gen)[0]
    return z.float().cpu(), captures

def continuation_scheduler(captured, k, history, grid):
    s = scheduler(20)
    old = captured['history']
    if grid == 'tail':
        if history == 'keep':
            for field,value in old.items():
                setattr(s,field,move(value,'cpu' if field=='sigmas' else 'cuda'))
            timesteps = s.timesteps[k-1:]
        else:
            s.timesteps = old['timesteps'][k-1:].cuda()
            s.sigmas = old['sigmas'][k-1:].clone()
            s.num_inference_steps = len(s.timesteps)
            timesteps = s.timesteps
    else:
        n = int(grid)
        sigmas = torch.linspace(captured['sigma'],0,n+1)
        ts = (sigmas[:-1]*1000).cuda().to(torch.int64)
        if history == 'keep':
            for field,value in old.items():
                setattr(s,field,move(value,'cpu' if field=='sigmas' else 'cuda'))
            s.sigmas = torch.cat((old['sigmas'][:k-1],sigmas))
            s.timesteps = torch.cat((old['timesteps'][:k-1].cuda(),ts))
            s.num_inference_steps = len(s.timesteps)
        else:
            s = scheduler(n)
            s.sigmas = sigmas
            s.timesteps = ts
        timesteps = ts
    assert len(s.sigmas)==len(s.timesteps)+1
    expected_index = k-1 if history=='keep' else None
    assert s.step_index==expected_index
    start_index=k-1 if history=='keep' else 0
    assert float(s.sigmas[start_index])==captured['sigma']
    return s,timesteps

@torch.no_grad()
def resume(engine, captured, k, state, history, grid):
    s,ts = continuation_scheduler(captured,k,history,grid)
    z = state.cuda().clone()
    gen = torch.Generator(device='cuda')
    gen.set_state(captured['rng_state'])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for t in ts:
            z = s.step(predict(engine,z,t),t,z,return_dict=False,generator=gen)[0]
    return z.float().cpu()
