"""Evaluate a trained YOLOv5 model on the labelled test images.

Outputs summary statistics and report figures used in report.md:
- per-GT matching (correct / misclassified / missed)
- predicted-box false positives
- centre-coordinate and box-size errors
- example panels for correct, misclassified, missed and poorly localised cases
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(label_path, w, h):
    gts = []
    if not label_path.exists():
        return gts
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, x, y, bw, bh = parts
        c = int(c); x, y, bw, bh = map(float, (x, y, bw, bh))
        gts.append({"cls": c, "xyxy": np.array([(x - bw / 2) * w, (y - bh / 2) * h,
                                                (x + bw / 2) * w, (y + bh / 2) * h]),
                    "norm": [x, y, bw, bh]})
    return gts


def draw_box(img, xyxy, color, text):
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), color, -1)
    cv2.putText(img, text, (x1 + 2, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="../num1to6dataset/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="report-tools/analysis")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(data["path"])
    img_dir = root / data.get("test", data["val"])
    label_dir = root / "labels" / img_dir.name
    outdir = Path(args.outdir) / args.tag
    outdir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    labelled = [p for p in image_paths if (label_dir / (p.stem + ".txt")).exists()]

    model = YOLO(args.weights)
    results = model.predict(source=[str(p) for p in labelled], imgsz=args.imgsz, conf=args.conf,
                            batch=16, device=args.device, verbose=False, stream=True)

    gt_records = []
    pred_records = []
    per_class = {c: {"gt": 0, "correct": 0, "misclassified": 0, "missed": 0, "tp": 0,
                     "fp": 0, "confusions": {}} for c in range(len(data["names"]))}
    center_errors, iou_values, width_errors, height_errors = [], [], [], []
    examples = {"correct": [], "misclassified": [], "missed": [], "localization": []}
    misclassified_records = []

    for res in results:
        img_path = Path(res.path)
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gts = load_gt(label_dir / (img_path.stem + ".txt"), w, h)
        preds = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls in zip(xyxy, confs, clss):
                preds.append({"cls": int(cls), "xyxy": box, "conf": float(conf)})
        preds.sort(key=lambda d: -d["conf"])

        # Greedy same-class matching, highest confidence first.
        used_gt = set()
        tp_pred = set()
        for pi, p in enumerate(preds):
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gts):
                if gi in used_gt or g["cls"] != p["cls"]:
                    continue
                v = iou_xyxy(p["xyxy"], g["xyxy"])
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_gi >= 0 and best_iou >= 0.5:
                used_gt.add(best_gi)
                tp_pred.add(pi)
                g = gts[best_gi]
                dx = (p["xyxy"][0] + p["xyxy"][2]) / 2 - (g["xyxy"][0] + g["xyxy"][2]) / 2
                dy = (p["xyxy"][1] + p["xyxy"][3]) / 2 - (g["xyxy"][1] + g["xyxy"][3]) / 2
                center_errors.append(float(np.hypot(dx, dy)))
                iou_values.append(float(best_iou))
                width_errors.append(float((p["xyxy"][2] - p["xyxy"][0]) - (g["xyxy"][2] - g["xyxy"][0])))
                height_errors.append(float((p["xyxy"][3] - p["xyxy"][1]) - (g["xyxy"][3] - g["xyxy"][1])))
                per_class[g["cls"]]["correct"] += 1
                per_class[g["cls"]]["tp"] += 1
                p["matched_gt"] = best_gi
                p["iou"] = best_iou
                p["status"] = "tp"
            else:
                p["status"] = "fp"

        # Per-GT classification: use the highest-IoU prediction of any class.
        for gi, g in enumerate(gts):
            per_class[g["cls"]]["gt"] += 1
            if gi in used_gt:
                status = "correct"
            else:
                best_iou, best_pi = 0.0, -1
                for pi, p in enumerate(preds):
                    v = iou_xyxy(p["xyxy"], g["xyxy"])
                    if v > best_iou:
                        best_iou, best_pi = v, pi
                if best_pi >= 0 and best_iou >= 0.5:
                    status = "misclassified"
                    per_class[g["cls"]]["misclassified"] += 1
                    pc = preds[best_pi]["cls"]
                    per_class[g["cls"]]["confusions"][str(pc)] = per_class[g["cls"]]["confusions"].get(str(pc), 0) + 1
                    g["pred_cls"] = pc
                    misclassified_records.append({
                        "image": img_path.name,
                        "gt_cls": g["cls"],
                        "pred_cls": pc,
                        "iou": float(best_iou),
                        "conf": float(preds[best_pi]["conf"]),
                    })
                else:
                    status = "missed"
                    per_class[g["cls"]]["missed"] += 1
            g["status"] = status

        for gi, g in enumerate(gts):
            if g["status"] == "correct":
                # find matched pred for IoU
                pi = next((i for i, p in enumerate(preds) if p.get("matched_gt") == gi), None)
                if pi is not None and preds[pi].get("iou", 0) < 0.75:
                    if len(examples["localization"]) < 8:
                        examples["localization"].append((img_path, gts, preds, gi))
            if g["status"] == "misclassified" and len(examples["misclassified"]) < 8:
                examples["misclassified"].append((img_path, gts, preds, gi))
            if g["status"] == "missed" and len(examples["missed"]) < 8:
                examples["missed"].append((img_path, gts, preds, gi))
        # a fully correct image: >=4 GT, all correct, >=0.8 mean IoU, all predictions matched
        if len(gts) >= 4 and all(g["status"] == "correct" for g in gts) and all(p["status"] == "tp" for p in preds):
            mean_iou = np.mean([p.get("iou", 0) for p in preds])
            if mean_iou >= 0.85 and len(examples["correct"]) < 8:
                examples["correct"].append((img_path, gts, preds, None))

        for pi, p in enumerate(preds):
            if p["status"] == "fp":
                per_class[p["cls"]]["fp"] += 1

        gt_records.append({"image": img_path.name, "gt": len(gts), "pred": len(preds),
                           "tp": sum(1 for p in preds if p["status"] == "tp")})
        pred_records.append(preds)

    summary = {
        "weights": args.weights,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "images": len(labelled),
        "gt_boxes": int(sum(v["gt"] for v in per_class.values())),
        "tp": int(sum(v["tp"] for v in per_class.values())),
        "fp": int(sum(v["fp"] for v in per_class.values())),
        "correct": int(sum(v["correct"] for v in per_class.values())),
        "misclassified": int(sum(v["misclassified"] for v in per_class.values())),
        "missed": int(sum(v["missed"] for v in per_class.values())),
        "per_class": per_class,
        "center_error_px": {
            "mean": float(np.mean(center_errors)) if center_errors else None,
            "median": float(np.median(center_errors)) if center_errors else None,
            "p90": float(np.percentile(center_errors, 90)) if center_errors else None,
            "max": float(np.max(center_errors)) if center_errors else None,
            "n": len(center_errors),
        },
        "iou": {
            "mean": float(np.mean(iou_values)) if iou_values else None,
            "median": float(np.median(iou_values)) if iou_values else None,
        },
        "width_error_px": {
            "mean": float(np.mean(width_errors)) if width_errors else None,
            "median": float(np.median(width_errors)) if width_errors else None,
        },
        "height_error_px": {
            "mean": float(np.mean(height_errors)) if height_errors else None,
            "median": float(np.median(height_errors)) if height_errors else None,
        },
        "misclassified_records": misclassified_records,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "per_image.json").write_text(json.dumps(gt_records, ensure_ascii=False, indent=2), encoding="utf-8")
    # keep raw centre errors for later comparison
    np.save(outdir / "center_errors.npy", np.array(center_errors))
    np.save(outdir / "ious.npy", np.array(iou_values))

    # Histogram of centre error and IoU.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if center_errors:
        axes[0].hist(center_errors, bins=40, color="#3b82f6", edgecolor="white")
        axes[0].axvline(np.mean(center_errors), color="#ef4444", ls="--",
                        label=f"均值 {np.mean(center_errors):.2f}px")
        axes[0].axvline(np.median(center_errors), color="#10b981", ls=":",
                        label=f"中位数 {np.median(center_errors):.2f}px")
        axes[0].legend()
    axes[0].set_xlabel("预测框与标注框中心距离 / 像素")
    axes[0].set_ylabel("目标数")
    axes[0].set_title("中心坐标误差分布")
    axes[0].grid(alpha=0.25)
    if iou_values:
        axes[1].hist(iou_values, bins=40, color="#8b5cf6", edgecolor="white")
        axes[1].axvline(np.mean(iou_values), color="#ef4444", ls="--",
                        label=f"均值 {np.mean(iou_values):.3f}")
        axes[1].legend()
    axes[1].set_xlabel("预测框与标注框 IoU")
    axes[1].set_ylabel("目标数")
    axes[1].set_title("匹配目标的 IoU 分布")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "center_error_hist.png", dpi=180)
    plt.close(fig)

    # Example panels.
    titles = {"correct": "识别正确示例", "misclassified": "类别识别错误示例",
              "missed": "漏检示例", "localization": "定位不准确示例"}
    for key, items in examples.items():
        if not items:
            continue
        chosen = []
        seen = set()
        for it in items:
            if it[0].name in seen:
                continue
            seen.add(it[0].name)
            chosen.append(it)
            if len(chosen) == 2:
                break
        n = len(chosen)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 5.4))
        if n == 1:
            axes = [axes]
        for ax, (img_path, gts, preds, focus) in zip(axes, chosen):
            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            canvas = img.copy()
            for gi, g in enumerate(gts):
                color = (0, 220, 0) if g["status"] == "correct" else (255, 165, 0)
                if g["status"] == "missed":
                    color = (255, 165, 0)
                label = f"GT {g['cls'] + 1}"
                if g["status"] == "misclassified":
                    label += f" (pred {g.get('pred_cls', '?') + 1})"
                draw_box(canvas, g["xyxy"], color, label)
            for p in preds:
                if p["status"] == "fp":
                    draw_box(canvas, p["xyxy"], (220, 0, 0), f"FP {p['cls'] + 1} {p['conf']:.2f}")
            ax.imshow(canvas)
            ax.set_title(f"{titles[key]} - {img_path.name}", fontsize=10)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(outdir / f"example_{key}.png", dpi=170)
        plt.close(fig)

    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_class", "misclassified_records")},
                     ensure_ascii=False, indent=2))
    print("per-class:", json.dumps(summary["per_class"], ensure_ascii=False))


if __name__ == "__main__":
    main()
