from pathlib import Path

backup = Path(r"D:\deepseek\label_backup\labels_test_original")
root = Path(r"D:\deepseek\num1to6dataset\labels\test")
cap = Path("report-tools/captures")
cap.mkdir(exist_ok=True)

cases = [
    ("photo_20250716_153030_003.txt", "fix_classid.txt"),
    ("photo_20250718_004202_006.txt", "fix_conflict.txt"),
]
for name, out in cases:
    lines = [f"=== 清洗前 labels/test/{name} ==="]
    lines += (backup / name).read_text(encoding="utf-8").splitlines()
    lines += ["", f"=== 清洗后 labels/test/{name} ==="]
    lines += (root / name).read_text(encoding="utf-8").splitlines()
    lines += ["", "清洗规则：冲突保留 Updated upstream 一侧；类别 15-20 → 0-5；类别 1-6 → 0-5。"]
    (cap / out).write_text("\n".join(lines), encoding="utf-8")
print("ok")
