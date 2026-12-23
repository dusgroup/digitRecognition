from pathlib import Path
import collections
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

root = Path("../num1to6dataset")
stats = {}
for split in ["train", "val", "test"]:
    imgs = {p.stem for p in Path(root / "images", split).glob("*.jpg")}
    counter = collections.Counter()
    n_img = 0
    for p in Path(root / "labels", split).glob("*.txt"):
        if p.stem not in imgs:
            continue
        lines = [line for line in p.read_text().splitlines() if line.strip()]
        if not lines:
            continue
        n_img += 1
        for line in lines:
            parts = line.split()
            if len(parts) == 5:
                counter[int(parts[0])] += 1
    stats[split] = {
        "images": n_img,
        "boxes": sum(counter.values()),
        "per_class": {str(k): counter[k] for k in range(6)},
    }

print(json.dumps(stats, ensure_ascii=False, indent=2))
out = Path("report-tools/analysis")
out.mkdir(parents=True, exist_ok=True)
(out / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(6)
w = 0.26
for i, (split, color) in enumerate(zip(["train", "val", "test"], ["#3b82f6", "#10b981", "#f59e0b"])):
    values = [stats[split]["per_class"][str(k)] for k in range(6)]
    ax.bar(x + (i - 1) * w, values, w, color=color,
           label=f"{split} ({stats[split]['images']} 张, {stats[split]['boxes']} 框)")
ax.set_xticks(x)
ax.set_xticklabels([f"数字 {k + 1}" for k in range(6)])
ax.set_ylabel("边界框数量")
ax.set_title("num1to6dataset 各类别样本分布（清洗后）")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("report-pics/dataset_class_distribution.png", dpi=170)
print("saved")
