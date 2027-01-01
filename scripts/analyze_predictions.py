"""Predict on the final test images, then diagnose classification/localization."""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("DSH_WORK_DIR", Path(__file__).resolve().parents[2]))
REPO = ROOT / "digitRecognition"
DATA = ROOT / "num1to6dataset"
sys.path.insert(0, str(REPO))
from ultralytics import YOLO


def iou_box(a, b):
    ax1, ax2, ay1, ay2 = a["cx"] - a["w"] / 2, a["cx"] + a["w"] / 2, a["cy"] - a["h"] / 2, a["cy"] + a["h"] / 2
    bx1, bx2, by1, by2 = b["cx"] - b["w"] / 2, b["cx"] + b["w"] / 2, b["cy"] - b["h"] / 2, b["cy"] + b["h"] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter + 1e-12)


def load_gt(stem):
    rows = []
    for line in (DATA / "labels" / "test" / (stem + ".txt")).read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = line.split()
            rows.append({"class": int(c), "cx": float(cx), "cy": float(cy), "w": float(w), "h": float(h)})
    return rows


def load_pred(stem, folder):
    p = folder / (stem + ".txt")
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                c, cx, cy, w, h, conf = line.split()
                rows.append({"class": int(c), "cx": float(cx), "cy": float(cy), "w": float(w), "h": float(h), "conf": float(conf)})
    return rows


def stats(v):
    a = np.asarray(v, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std()),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())} if len(a) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--skip-predict", action="store_true")
    args = ap.parse_args()
    pred_root = REPO / "runs" / "analysis"
    out_img_dir = pred_root / args.name
    label_dir = out_img_dir / "labels"
    if not args.skip_predict:
        model = YOLO(str(Path(args.weights).resolve()))
        model.predict(source=str((DATA / "images" / "test").resolve()), imgsz=args.imgsz, conf=args.conf, iou=0.7,
                      save=True, save_txt=True, save_conf=True, project=str(pred_root), name=args.name,
                      exist_ok=True, batch=16, device=0, verbose=False)
    images = sorted((DATA / "images" / "test").glob("*.jpg"))
    tp_records, classification_errors, localization_errors, misses, false_positives = [], [], [], [], []
    per_class_tp = Counter()
    gt_total = 0
    loc_hits_any = 0
    for image_path in images:
        stem = image_path.stem
        with Image.open(image_path) as im:
            W, H = im.size
        gts = load_gt(stem)
        preds = [p for p in load_pred(stem, label_dir) if p["conf"] >= args.conf]
        gt_total += len(gts)
        # Class-aware greedy one-to-one matching at IoU >= 0.5.
        candidates = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                if g["class"] == p["class"]:
                    v = iou_box(g, p)
                    if v >= 0.5:
                        candidates.append((v, p["conf"], gi, pi))
        candidates.sort(reverse=True)
        matched_g, matched_p = set(), set()
        for v, conf, gi, pi in candidates:
            if gi in matched_g or pi in matched_p:
                continue
            matched_g.add(gi)
            matched_p.add(pi)
            g, p = gts[gi], preds[pi]
            per_class_tp[g["class"]] += 1
            dx, dy = (p["cx"] - g["cx"]) * W, (p["cy"] - g["cy"]) * H
            tp_records.append({
                "image": image_path.name, "gt_class": g["class"] + 1, "pred_class": p["class"] + 1,
                "iou": round(v, 4), "confidence": round(p["conf"], 4),
                "dx_px": round(dx, 3), "dy_px": round(dy, 3),
                "center_error_px": round(math.hypot(dx, dy), 3),
                "width_error_px": round(abs(p["w"] - g["w"]) * W, 3),
                "height_error_px": round(abs(p["h"] - g["h"]) * H, 3),
                "gt_bbox_px": [round(g["cx"] * W, 2), round(g["cy"] * H, 2), round(g["w"] * W, 2), round(g["h"] * H, 2)],
                "pred_bbox_px": [round(p["cx"] * W, 2), round(p["cy"] * H, 2), round(p["w"] * W, 2), round(p["h"] * H, 2)],
            })
        # Classification / localization / miss diagnosis for unmatched GT.
        for gi, g in enumerate(gts):
            best_any = max([iou_box(g, p) for p in preds], default=0.0)
            loc_hits_any += best_any >= 0.5
            if gi in matched_g:
                continue
            best_pi, best_v = max(((pi, iou_box(g, p)) for pi, p in enumerate(preds) if pi not in matched_p),
                                  key=lambda x: x[1], default=(None, 0.0))
            if best_pi is not None and best_v >= 0.5:
                matched_p.add(best_pi)
                p = preds[best_pi]
                classification_errors.append({"image": image_path.name, "gt_class": g["class"] + 1,
                                              "pred_class": p["class"] + 1, "iou": round(best_v, 4),
                                              "confidence": round(p["conf"], 4), "type": "classification"})
            elif best_pi is not None and best_v >= 0.1:
                localization_errors.append({"image": image_path.name, "gt_class": g["class"] + 1,
                                            "pred_class": preds[best_pi]["class"] + 1, "iou": round(best_v, 4),
                                            "confidence": round(preds[best_pi]["conf"], 4), "type": "localization"})
            else:
                misses.append({"image": image_path.name, "gt_class": g["class"] + 1,
                               "best_iou": round(best_v, 4), "type": "miss"})
        for pi, p in enumerate(preds):
            if pi in matched_p:
                continue
            best_gt_iou = max([iou_box(g, p) for g in gts], default=0.0)
            false_positives.append({"image": image_path.name, "pred_class": p["class"] + 1, "confidence": round(p["conf"], 4),
                                    "best_gt_iou": round(best_gt_iou, 4),
                                    "kind": "duplicate_or_extra_box" if best_gt_iou >= 0.5 else "background_or_spurious"})
    tp = len(tp_records)
    n_pred = len(tp_records) + len(classification_errors) + len(false_positives)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / gt_total if gt_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "name": args.name, "weights": Path(args.weights).as_posix(), "score_threshold": args.conf,
        "imgsz": args.imgsz, "gt_objects": gt_total,
        "tp_class_aware_iou50": tp, "predicted_boxes": n_pred,
        "false_negative_class_aware": gt_total - tp, "false_positive": n_pred - tp,
        "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6),
        "localization_hits_any_class_iou50": loc_hits_any,
        "localization_recall_any_class_iou50": round(loc_hits_any / gt_total, 6),
        "tp_by_digit_1_to_6": {str(i + 1): per_class_tp[i] for i in range(6)},
        "error_counts": {"classification": len(classification_errors), "localization": len(localization_errors),
                         "miss": len(misses), "false_positive_or_duplicate": len(false_positives)},
        "tp_iou": stats([r["iou"] for r in tp_records]),
        "tp_center_error_px": stats([r["center_error_px"] for r in tp_records]),
        "tp_abs_dx_px": stats([abs(r["dx_px"]) for r in tp_records]),
        "tp_abs_dy_px": stats([abs(r["dy_px"]) for r in tp_records]),
        "tp_width_error_px": stats([r["width_error_px"] for r in tp_records]),
        "tp_height_error_px": stats([r["height_error_px"] for r in tp_records]),
        "tp_confidence": stats([r["confidence"] for r in tp_records]),
    }
    leakage = json.loads((ROOT / "audit" / "leakage_followup.json").read_text(encoding="utf-8"))
    overlap_images = {name for g in leakage["overlap"] for name in g["test"]}
    summary["subsets"] = {}
    for key, members, nimg in (
        ("overlap_session_images", overlap_images, len(overlap_images)),
        ("session_disjoint_images", {p.name for p in images} - overlap_images, len(images) - len(overlap_images)),
    ):
        sub_tp = [r for r in tp_records if r["image"] in members]
        sub_err = sum(1 for r in classification_errors + false_positives if r["image"] in members)
        n_gt = nimg * 6
        rec = len(sub_tp) / n_gt
        prec = len(sub_tp) / (len(sub_tp) + sub_err) if len(sub_tp) + sub_err else 0.0
        summary["subsets"][key] = {
            "images": nimg, "gt_objects": n_gt, "tp": len(sub_tp),
            "precision": round(prec, 6), "recall": round(rec, 6),
            "classification_errors": sum(r["image"] in members for r in classification_errors),
            "localization_errors": sum(r["image"] in members for r in localization_errors),
            "misses": sum(r["image"] in members for r in misses),
            "center_error_px": stats([r["center_error_px"] for r in sub_tp]),
            "iou": stats([r["iou"] for r in sub_tp]),
        }
    payload = {"summary": summary, "tp_records": tp_records, "classification_errors": classification_errors,
               "localization_errors": localization_errors, "misses": misses, "false_positives": false_positives}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"predictions_{args.name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("classification errors sample:", classification_errors[:8])
    print("localization errors sample:", sorted(localization_errors, key=lambda x: x["iou"])[:5])
    print("misses sample:", misses[:8])
    print("largest center errors:", sorted(tp_records, key=lambda x: -x["center_error_px"])[:5])
    print("lowest IoU TP:", sorted(tp_records, key=lambda x: x["iou"])[:5])


if __name__ == "__main__":
    main()
