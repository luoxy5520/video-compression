import json
from pathlib import Path

root = Path(__file__).resolve().parent
items = json.loads((root.parent/"e2_9_lossless/inputs.json").read_text())
pool = json.loads((root.parent/"training_diagnosis/results/development_pool/rows.json").read_text())
for item in items:
    for row in pool:
        if row["video"] == item["path"] and row["method"] in (
                "H264_medium_QP22", "H264_medium_QP28", "H264_medium_QP32"):
            item["targets"][row["method"]] = dict(bytes=row["actual_bytes"], psnr_y=row["psnr_y"])
    assert len(item["targets"]) == 6
assert len(items)==18
(root/"inputs.json").write_text(json.dumps(items,indent=2))
