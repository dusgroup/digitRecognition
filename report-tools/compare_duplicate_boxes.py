from pathlib import Path
import hashlib
import math
import numpy as np

root = Path(r"D:\deepseek\num1to6dataset")


def boxes(path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        a = line.split()
        if len(a) == 5:
            c = int(a[0]); x, y, w, h = map(float, a[1:])
            out.append((c, x, y, w, h))
    return out


def xyxy(b):
    c, x, y, w, h = b
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def iou(a, b):
    ax1, ay1, ax2, ay2 = xyxy(a)
    bx1, by1, bx2, by2 = xyxy(b)
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0


train_by_hash = {}
for p in (root / "images/train").glob("*.jpg"):
    train_by_hash[hashlib.md5(p.read_bytes()).hexdigest()] = p.stem

ious = []
class_same = 0
class_total = 0
images = 0
for p in (root / "images/test").glob("*.jpg"):
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h not in train_by_hash:
        continue
    images += 1
    tb = boxes(root / "labels/test" / (p.stem + ".txt"))
    rb = boxes(root / "labels/train" / (train_by_hash[h] + ".txt"))
    used = set()
    for b in tb:
        best, bi = 0, -1
        for i, rb_i in enumerate(rb):
            if i in used:
                continue
            v = iou(b, rb_i)
            if v > best:
                best, bi = v, i
        if bi >= 0:
            used.add(bi)
            ious.append(best)
            class_same += int(b[0] == rb[bi][0])
            class_total += 1

ious = np.array(ious)
print("duplicate images", images, "matched boxes", len(ious))
print("IoU mean", ious.mean(), "median", np.median(ious), "p10", np.percentile(ious, 10),
      "below0.5", (ious < 0.5).mean(), "below0.75", (ious < 0.75).mean())
print("class same", class_same, "/", class_total)
