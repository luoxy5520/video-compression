import csv
import json
from pathlib import Path
root=Path(__file__).resolve().parent
e2=root.parent
def read(p):
    with (e2/p).open() as f:
        return list(csv.DictReader(f))
fine={r["sample"]:float(r["ratio"]) for r in read("e2_8_rate_distortion/results/stage3_extended/metrics.csv") if r["label"]=="base_near"}
items={r["path"]:dict(sample=Path(r["path"]).parent.name,path=r["path"],fine=fine.get(Path(r["path"]).parent.name),targets={}) for r in json.loads((e2/"dataset_manifest.json").read_text())["records"] if r["role"]=="historical_development"}
for row in read("training_diagnosis/results/precision_comparison/matched_rate_comparison.csv"):
    method=row["method"]
    if method in ("P3_D42_low1000_P3","P3_D42_3000_step2000"):
        items[row["video"]]["targets"][method]=dict(bytes=int(float(row["actual_bytes"])),psnr_y=float(row["psnr_y"]))
for row in read("e2_3_glvc_alignment/metrics/resume_rows.csv"):
    if row["model"]=="F3" and row["video"] in items:
        items[row["video"]]["targets"]["F3"]=dict(bytes=int(row["bytes"]),psnr_y=float(row["psnr_y"]))
assert len(items)==18 and all(len(x["targets"])==3 for x in items.values())
(root/"inputs.json").write_text(json.dumps(list(items.values()),indent=2))
