import sys,json,platform,importlib.metadata
from pathlib import Path
from codec_temporal import sha
from train_temporal import R,records
from common import save
out=R/'results/provenance';out.mkdir(parents=True,exist_ok=True)
for p in (R/'artifacts').glob('*/training.json'):(out/(p.parent.name+'_training.json')).write_bytes(p.read_bytes())
tr,dv=records();save(out/'data_split.json',dict(train=tr,development=dv))
paths=list(R.glob('*.py'))+[R.parent/'experiment_2/codec.py',R.parent/'experiment_2/dataset_manifest.json',R.parent/'experiment_2/requirements-lock.txt']
save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),packages={n:importlib.metadata.version(n) for n in ('torch','compressai','numpy','matplotlib','pytorch-msssim')},sources={str(p.relative_to(R.parent)):sha(p) for p in paths if p.exists()},scope='only 42 training and 18 historical development records; no sealed test access'))
