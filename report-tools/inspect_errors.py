import json
import collections
from pathlib import Path

for tag in ["baseline"]:
    data = json.loads(Path(f"report-tools/analysis/{tag}/summary.json").read_text(encoding="utf-8"))
    recs = data["misclassified_records"]
    by_img = collections.Counter(r["image"] for r in recs)
    print(tag, "misclassified boxes:", len(recs), "images:", len(by_img))
    for img, n in by_img.most_common(20):
        pair = collections.Counter((r["gt_cls"], r["pred_cls"]) for r in recs if r["image"] == img)
        print(img, n, dict(pair))
