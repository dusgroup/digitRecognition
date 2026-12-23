"""Repair the malformed annotations found in num1to6dataset/labels/test.

Two problems were found in the upstream test labels:
1. 13 files still contain Git conflict markers (<<<<<<< / ======= / >>>>>>>).
2. 39 files use class ids 15-20 or 1-6 instead of the 0-5 ids expected by data.yaml.

This script keeps the upstream side of each conflict, remaps class ids to 0-5 and
writes clean YOLO label files. Originals are copied to a backup directory outside
the repository before any change.
"""
from pathlib import Path
import shutil

ROOT = Path(r"D:\deepseek\num1to6dataset")
LABELS = ROOT / "labels" / "test"
BACKUP = Path(r"D:\deepseek\label_backup\labels_test_original")


def parse_lines(text):
    out = []
    for line in text.splitlines():
        a = line.split()
        if len(a) == 5:
            try:
                c = int(a[0]); x, y, w, h = map(float, a[1:])
            except ValueError:
                continue
            if 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1:
                out.append([c, x, y, w, h])
    return out


def clean_one(p):
    text = p.read_text(encoding="utf-8", errors="replace")
    changed = False
    note = ""
    if "<<<<<<<" in text:
        keep = []
        in_upstream = False
        for line in text.splitlines():
            if line.startswith("<<<<<<<"):
                in_upstream = True
                continue
            if line.startswith("======="):
                in_upstream = False
                continue
            if line.startswith(">>>>>>>"):
                continue
            if in_upstream:
                keep.append(line)
        text = "\n".join(keep) + "\n"
        changed = True
        note = "conflict"
    rows = parse_lines(text)
    classes = {r[0] for r in rows}
    remap = None
    if classes and max(classes) > 5:
        if classes.issubset(set(range(15, 21))):
            remap = {c: c - 15 for c in range(15, 21)}
            note = (note + "+15-20->0-5").strip("+")
        elif classes.issubset(set(range(1, 7))):
            remap = {c: c - 1 for c in range(1, 7)}
            note = (note + "+1-6->0-5").strip("+")
    elif classes and min(classes) >= 1 and max(classes) <= 6 and 0 not in classes:
        # class ids 1..6 are one-based versions of 0..5
        remap = {c: c - 1 for c in range(1, 7)}
        note = (note + "+1-6->0-5").strip("+")
    if remap:
        for r in rows:
            r[0] = remap.get(r[0], r[0])
        changed = True
    out = "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows)
    if out:
        out += "\n"
    new_text = out
    if new_text != p.read_text(encoding="utf-8", errors="replace"):
        changed = True
    if changed:
        p.write_text(new_text, encoding="utf-8")
    return changed, note, rows


def main():
    BACKUP.mkdir(parents=True, exist_ok=True)
    files = sorted(LABELS.glob("*.txt"))
    stats = {"changed": 0, "conflict": 0, "remap": 0}
    for p in files:
        b = BACKUP / p.name
        if not b.exists():
            shutil.copy2(p, b)
        changed, note, rows = clean_one(p)
        if changed:
            stats["changed"] += 1
            if "conflict" in note:
                stats["conflict"] += 1
            if "->" in note:
                stats["remap"] += 1
            print(f"{p.name}: {note} ({len(rows)} boxes)")
    print("stats", stats, "total files", len(files))


if __name__ == "__main__":
    main()
