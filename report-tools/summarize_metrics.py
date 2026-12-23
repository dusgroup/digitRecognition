import json
import re
from pathlib import Path

base = Path("runs/test/test_baseline")
imp = Path("runs/test/test_improved")


def parse_paper(txt):
    out = {}
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    for line in lines:
        if line.startswith("|") and "all(平均数据)" in line:
            vals = [v.strip() for v in line.strip("|").split("|")]
            out["overall"] = {
                "precision": float(vals[1]), "recall": float(vals[2]), "f1": float(vals[3]),
                "map50": float(vals[4]), "map75": float(vals[5]), "map50_95": float(vals[6]),
            }
        if line.startswith("|") and "Model File Size" not in line and "GFLOPs" not in line and re.match(r"^\| *7\.1", line):
            vals = [v.strip() for v in line.strip("|").split("|")]
            out["model"] = {
                "gflops": float(vals[0]),
                "params": vals[1],
                "preprocess_s": float(vals[2].rstrip("s")),
                "inference_s": float(vals[3].rstrip("s")),
                "postprocess_s": float(vals[4].rstrip("s")),
                "fps_total": float(vals[5]),
                "fps_inference": float(vals[6]),
                "size_mb": float(vals[7].rstrip("MB")),
            }
        if line.startswith("|") and ("huoxiang" in line):
            vals = [v.strip() for v in line.strip("|").split("|")]
            out.setdefault("per_class", {})[vals[0]] = {
                "precision": float(vals[1]), "recall": float(vals[2]), "f1": float(vals[3]),
                "map50": float(vals[4]), "map75": float(vals[5]), "map50_95": float(vals[6]),
            }
    return out


result = {}
for tag, d in [("baseline", base), ("improved", imp)]:
    result[tag] = {
        "val": parse_paper((d / "paper_data.txt").read_text(encoding="gbk")),
        "details": json.loads(Path(f"report-tools/analysis/{tag}/summary.json").read_text(encoding="utf-8")),
    }

Path("report-tools/analysis/metrics_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
for tag in ["baseline", "improved"]:
    print("==", tag)
    print("val overall", result[tag]["val"]["overall"])
    print("val model", result[tag]["val"]["model"])
    det = result[tag]["details"]
    print("detect", {k: det[k] for k in ["tp", "fp", "correct", "misclassified", "missed", "center_error_px", "iou"]})
