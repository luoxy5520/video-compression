import sys,json,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'scripts'));from diagnose import records,tensor,save,sha
while not all((R/f'metrics/heldout_generation{i}.json').exists() for i in (0,1)):time.sleep(10)
new=sum([json.loads((R/f'metrics/heldout_lane{i}.json').read_text()) for i in (0,1)],[]);test=[r for r in new if r['role']=='independent_test'];tr,dev=records();old=tr+dev
assert len(test)==32 and len({r['prompt'] for r in test})==32 and not ({r['prompt'].strip().lower() for r in test}&{r['prompt'].strip().lower() for r in old});assert not ({r['seed'] for r in test}&{r['seed'] for r in old})
hashes={sha(r['path']) for r in old};assert not hashes&{r['sha256'] for r in test};assert all(sha(r['path'])==r['sha256'] for r in new)
def feature(r):
 x=tensor(r).float();x=F.adaptive_avg_pool2d(x,(4,4));x=x-x.mean((-1,-2),keepdim=True);return F.normalize(x.flatten(),dim=0)
a=torch.stack([feature(r) for r in test]);b=torch.stack([feature(r) for r in old]);cross=a@b.T;within=a@a.T;within.fill_diagonal_(-1);frozen=json.loads((R/'metrics/final_model_selection.json').read_text());assert {r['selection_checkpoint_sha256'] for r in new}=={sha(frozen['selected']['checkpoint'])}
save(R/'metrics/independent_data_audit.json',dict(independent_videos=32,long_videos=4,prompts_disjoint=True,seeds_disjoint=True,exact_hash_disjoint=True,all_input_hashes_unchanged=True,final_model_unchanged=True,max_centered_pooled_latent_cosine_vs_train_dev=cross.max().item(),max_test_pair_cosine=within.max().item(),coarse_near_duplicate_threshold=.995,coarse_near_duplicate_flags=int((cross>.995).sum())+int((within>.995).sum()/2),note='Coarse content audit, not proof of semantic independence; no cases excluded based on compression outcomes.'))
