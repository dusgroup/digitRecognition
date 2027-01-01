"""Create comparison figures for baseline and improved experiments."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

root = Path("runs/train/YOLOv5")
tags = [("baseline", "基线（640, 默认增强）", "#3b82f6"),
        ("improved", "改进（640, 翻转关闭+末期关闭Mosaic）", "#ef4444")]


def load(tag):
    csv = root / tag / "results.csv"
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    return df


frames = [(tag, label, color, load(tag)) for tag, label, color in tags]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for tag, label, color, df in frames:
    axes[0, 0].plot(df["epoch"], df["metrics/mAP50(B)"], label=label, color=color, lw=2)
    axes[0, 1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label=label, color=color, lw=2)
    axes[1, 0].plot(df["epoch"], df["train/box_loss"], label=label, color=color, lw=1.5)
    axes[1, 1].plot(df["epoch"], df["train/cls_loss"], label=label, color=color, lw=1.5)
for ax, title in zip(axes.flat, ["验证集 mAP50", "验证集 mAP50-95", "训练 box_loss", "训练 cls_loss"]):
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("report-pics/training_curves_compare.png", dpi=170)
plt.close(fig)

# Centre error comparison
fig, ax = plt.subplots(figsize=(8, 4.2))
for tag, label, color in tags[:2]:
    path = Path("report-tools/analysis") / tag / "center_errors.npy"
    if path.exists():
        errors = np.load(path)
        ax.hist(errors, bins=35, alpha=0.55, color=color, label=f"{label}（均值 {errors.mean():.2f}px）")
ax.set_xlabel("中心坐标误差 / 像素")
ax.set_ylabel("目标数")
ax.set_title("测试集中心坐标误差分布对比")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("report-pics/center_error_compare.png", dpi=170)
plt.close(fig)
print("saved comparison figures")
