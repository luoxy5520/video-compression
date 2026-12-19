import json,hashlib,shutil,platform,time
from pathlib import Path
import torch,compressai
R=Path(__file__).resolve().parents[1];dst=R/'metrics/provenance';dst.mkdir(parents=True,exist_ok=True);manifest=[]
for folder in sorted((R/'artifacts').iterdir()):
    if not folder.is_dir():continue
    for name in ('config.json','training.json','curve.json','evaluation.json','pixels.json'):
        p=folder/name
        if p.exists():
            (dst/folder.name).mkdir(exist_ok=True);shutil.copy2(p,dst/folder.name/name)
    p=folder/'model.pt'
    if p.exists():manifest.append(dict(model=folder.name,path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(R/'metrics/model_manifest.json').write_text(json.dumps(manifest,indent=2));env=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,compressai=compressai.__version__,gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],remote_git_commit=None,git_note='Remote source snapshot has no .git; use source hashes.',source_sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in R.rglob('*.py')},manifest_sha256=hashlib.sha256((R.parent/'dataset_manifest.json').read_bytes()).hexdigest(),updated_unix=time.time());(R/'metrics/environment.json').write_text(json.dumps(env,indent=2))
