import torch,sys,csv,time,hashlib,json
from pathlib import Path
def generate():
    modeldir='/mnt/data_hdd/models/Wan2.1-T2V-1.3B'
    out=Path('ind214')
    out.mkdir(exist_ok=True)
    jobs=[dict(index=r['id']+'_'+k,seed=int(k),prompt=r['prompt'],frames=17) for r in csv.DictReader(open('locked214.csv')) for k in r['seeds'].split('|')]
    assert len(jobs)==24
    sys.path.insert(0,str(Path.home()/'Wan2.1'));import wan
    from wan.configs import WAN_CONFIGS
    import wan.modules.model as wm
    import torch.nn.functional as F
    def sdpa(q,k,v,q_lens=None,k_lens=None,dropout_p=0.,softmax_scale=None,q_scale=None,causal=False,window_size=(-1,-1),deterministic=False,dtype=torch.bfloat16,version=None):
        assert window_size==(-1,-1), 'Sliding window requires a separate validated mask'
        original=q.dtype;qq=q.transpose(1,2).to(dtype);kk=k.transpose(1,2).to(dtype);vv=v.transpose(1,2).to(dtype)
        if q_scale is not None:qq=qq*q_scale
        mask=None
        if k_lens is not None:mask=torch.arange(k.shape[1],device=k.device)[None,None,None,:]<k_lens.to(k.device)[:,None,None,None]
        if causal and mask is not None:mask=mask & torch.ones(q.shape[1],k.shape[1],device=q.device,dtype=torch.bool).tril()[None,None];causal=False
        result=F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,dropout_p=dropout_p,is_causal=causal,scale=softmax_scale).transpose(1,2)
        if q_lens is not None:result=result*(torch.arange(q.shape[1],device=q.device)[None,:,None,None]<q_lens.to(q.device)[:,None,None,None])
        return result.to(original)
    wm.flash_attention=sdpa
    pipe=None;rows=[]
    for j in jobs:
        p=out/(j['index']+'.pt')
        meta=p.with_suffix('.json')
        if meta.exists():
            assert json.loads(meta.read_text())['sha']==hashlib.sha256(p.read_bytes()).hexdigest()
            continue
        if pipe is None:
            pipe=wan.WanT2V(config=WAN_CONFIGS['t2v-1.3B'],checkpoint_dir=modeldir,device_id=0,rank=0,t5_cpu=False)
            # Preserve official diffusion sampling unchanged; intercept only final VAE decode.
            pipe.vae.decode=lambda zs:[z for z in zs]
        start=time.time();z=pipe.generate(j['prompt'],size=(832,480),frame_num=j['frames'],shift=5.,sample_solver='unipc',sampling_steps=50,guide_scale=5.,seed=j['seed'],offload_model=False);z=z.detach().float().cpu();assert list(z.shape)==[16,(j['frames']-1)//4+1,60,104];torch.save(z,p)
        meta.write_text(json.dumps(dict(**j,sha=hashlib.sha256(p.read_bytes()).hexdigest())))
        print(j['index'],flush=True)
torch.set_num_threads(4)
generate()
