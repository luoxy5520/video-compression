"""Generate new prompt/seed-disjoint DiT final latents only after model/protocol freeze. Native VAE decode bypassed."""
import sys,json,time,hashlib,subprocess
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));from diagnose import records,save,sha
PROMPTS=[
('low_motion','A locked camera observes a copper compass resting on dark slate beside a single folded linen napkin, soft overcast window light.'),
('low_motion','A still shot of three translucent green glass pears on a pale concrete shelf, faint dust drifting in a narrow sunbeam.'),
('low_motion','An ancient bronze key lies on blue velvet inside a quiet museum case, the camera remains still and reflections barely change.'),
('low_motion','A minimalist room with a hanging geometric mobile above a circular stone table, only a slight breeze moves the mobile.'),
('low_motion','An unmoving close-up of a violet mushroom growing out of moss on a fallen log with distant mist behind it.'),
('low_motion','A stationary camera frames a small lighthouse seen across a calm harbor at blue hour, a few gentle ripples cross the water.'),
('high_motion','Two hummingbirds dart around orange trumpet flowers in a sunny garden, wings rapid and sharply changing positions.'),
('high_motion','A skateboarder in a yellow jacket makes a fast turn through a plaza of wet black paving stones, camera tracks alongside.'),
('high_motion','Several bright glass marbles race around a spiraling wooden track, colliding and separating as the camera follows.'),
('high_motion','A mountain biker splashes through a shallow stream while the camera pans quickly from left to right.'),
('high_motion','A flock of white birds bursts upward from a red clay field against a stormy sky, the camera tilts to follow.'),
('high_motion','A playful otter tumbles through clear river water among smooth gray stones, bubbles and ripples follow each movement.'),
('high_motion','A soccer ball rolls and bounces rapidly across a patterned indoor court while two pairs of running shoes enter the frame.'),
('high_motion','Long colorful ribbons whip and twist in strong wind above a windswept hill, the camera moves around the pole.'),
('texture','A close camera glides over a dense mosaic made of thousands of tiny blue, gold and white ceramic tiles under grazing light.'),
('texture','A macro traveling shot passes across intricate frost crystals covering a red maple leaf, shallow depth of field changes slowly.'),
('texture','A camera slowly tracks across a market display of woven baskets, embroidered fabric and carved wooden boxes.'),
('texture','Sunlight patterns move across a dense bed of fern leaves as the camera gently travels forward through a greenhouse.'),
('texture','A detailed close-up of a peacock tail spreads across the screen while the feathers quiver in the breeze.'),
('texture','A camera moves past old brickwork covered with layered faded posters, colorful paper edges flutter in a light wind.'),
('texture','A top-down traveling view shows rippling sand dunes with hundreds of thin dark ridges and small windblown grains.'),
('texture','A slow camera movement explores sparkling mineral crystals inside a purple geode illuminated from the side.'),
('occlusion','A red bicycle passes repeatedly behind a row of narrow white pillars while the camera remains fixed.'),
('occlusion','A spotted cat walks through tall ornamental grass, disappearing and reappearing behind overlapping leaves.'),
('occlusion','People carrying colorful umbrellas cross behind a rain-streaked bus shelter window, overlapping as they pass.'),
('occlusion','A small toy train travels behind and between stacked wooden blocks on a table, its locomotive reappears through gaps.'),
('occlusion','A camera tracks a silver car moving behind tree trunks along a forest road, alternating shadow and full visibility.'),
('occlusion','A diver swims past thick strands of kelp that repeatedly hide parts of the diver and then drift aside.'),
('scene_change','A camera moves from a dim stone archway into a bright courtyard filled with orange flags and a splashing fountain.'),
('scene_change','A camera pans from a shadowy kitchen interior through an open door to a brightly lit snowy mountain landscape.'),
('scene_change','A close view of a spinning blue paper fan transitions to a wide scene of a busy lantern-lit festival street.'),
('scene_change','A moving camera leaves a narrow dark tunnel and reveals a sunny coastal road with white cliffs and turquoise water.')]

def run(lane):
    selection=R/'metrics/final_model_selection.json'
    while not selection.exists() or not (R/'metrics/test_catalog.json').exists():time.sleep(10)
    frozen=json.loads(selection.read_text());locked=sha(frozen['selected']['checkpoint']);out=R/'artifacts/resume/heldout';out.mkdir(exist_ok=True);modeldir='/mnt/data_hdd/models/Wan2.1-T2V-1.3B';train,dev=records();known={r['prompt'].strip().lower() for r in train+dev};assert all(p.lower() not in known for category,p in PROMPTS)
    jobs=[dict(index=i,category=c,prompt=p,seed=2026120300+i,frames=17,role='independent_test') for i,(c,p) in enumerate(PROMPTS)]
    for j in range(4):jobs.append(dict(index=32+j,category='long_sequence',prompt=PROMPTS[6+j%2][1]+' The continuous shot lasts longer without a cut.',seed=2026120400+j,frames=33 if j<2 else 65,role='long_sequence_test'))
    jobs=[j for j in jobs if j['index']%2==lane];sys.path.insert(0,str(Path.home()/'Wan2.1'));import wan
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
        folder=out/f'sample{j["index"]:02d}';folder.mkdir(exist_ok=True);p=folder/'final_latent.pt';meta=folder/'generation.json';assert sha(frozen['selected']['checkpoint'])==locked,'Frozen final checkpoint changed'
        if p.exists() and meta.exists():rows.append(json.loads(meta.read_text()));continue
        if pipe is None:
            pipe=wan.WanT2V(config=WAN_CONFIGS['t2v-1.3B'],checkpoint_dir=modeldir,device_id=0,rank=0,t5_cpu=False)
            # Preserve official diffusion sampling unchanged; intercept only final VAE decode.
            pipe.vae.decode=lambda zs:[z for z in zs]
        start=time.time();z=pipe.generate(j['prompt'],size=(832,480),frame_num=j['frames'],shift=5.,sample_solver='unipc',sampling_steps=50,guide_scale=5.,seed=j['seed'],offload_model=False);z=z.detach().float().cpu();assert list(z.shape)==[16,(j['frames']-1)//4+1,60,104];torch.save(z,p)
        row=dict(**j,path=str(p),shape=list(z.shape),sha256=sha(p),seconds=time.time()-start,wan_model_dir=modeldir,attention_backend='torch SDPA with explicit padding mask',sampling_steps=50,shift=5.,guide_scale=5.,solver='unipc',fps=16,source_vae_decode_executed=False,selection_checkpoint_sha256=locked,selection_frozen_unix=frozen['frozen_unix']);save(meta,row);rows.append(row);save(R/f'metrics/heldout_lane{lane}.json',rows);print('GENERATED',j['index'],j['frames'],row['seconds'],flush=True)
    save(R/f'metrics/heldout_lane{lane}.json',rows);save(R/f'metrics/heldout_generation{lane}.json',dict(state='complete',count=len(rows),final_checkpoint_sha256=locked))
if __name__=='__main__':
    torch.set_num_threads(4);run(int(sys.argv[1]))
