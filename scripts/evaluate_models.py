"""Evaluate one trained model on the cleaned 591-image final test set."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DSH_WORK_DIR", Path(__file__).resolve().parents[2]))
REPO = ROOT / "digitRecognition"
sys.path.insert(0, str(REPO))
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    weights = Path(args.weights).resolve()
    model = YOLO(str(weights))
    result = model.val(
        data=str((ROOT / "experiments" / "data_final_test.yaml").resolve()),
        split="test", imgsz=args.imgsz, batch=16, workers=0,
        project=str(REPO / "runs" / "test"), name=args.name, exist_ok=True,
        plots=True, verbose=True, device=0,
    )
    n_l, n_p, n_g, flops = model_info(model.model)
    names = list(result.names.values())
    per_class = {}
    for i, name in enumerate(names[:6]):
        per_class[name] = {
            "precision": float(result.box.p[i]), "recall": float(result.box.r[i]),
            "f1": float(result.box.f1[i]), "ap50": float(result.box.ap50[i]),
            "ap75": float(result.box.all_ap[i, 5]), "ap50_95": float(result.box.ap[i]),
            "ip": float(result.box.p[i]), "ir": float(result.box.r[i]),
        }
    cm_raw = np.asarray(result.confusion_matrix.matrix, dtype=float)
    cm_normalized = cm_raw / (cm_raw.sum(0, keepdims=True) + 1e-9)
    payload = {
        "name": args.name, "weights": weights.as_posix(), "imgsz": args.imgsz,
        "weight_mb": round(weights.stat().st_size / 1024 / 1024, 2),
        "layers": int(n_l), "parameters": int(n_p), "gradients": int(n_g), "gflops": float(flops),
        "overall": {k: float(v) for k, v in result.results_dict.items()},
        "speed_ms_per_image": {k: float(v) for k, v in result.speed.items()},
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_normalized": cm_normalized.tolist(),
        "classes": names,
        "results_saved_to": str(result.save_dir),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / f"evaluation_{args.name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== FINAL TEST METRICS", args.name, "===")
    print(json.dumps({k: payload[k] for k in ("weight_mb", "layers", "parameters", "gflops", "overall", "speed_ms_per_image", "per_class")}, indent=2, ensure_ascii=False))
    print("Raw confusion matrix:")
    for row in payload["confusion_matrix_raw"]:
        print("  ", [round(x, 1) if isinstance(x, float) else x for x in row])


if __name__ == "__main__":
    main()
