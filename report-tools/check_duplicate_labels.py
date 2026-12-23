from pathlib import Path
import hashlib
import collections
import math
import pickle

root = Path(r"D:\deepseek\num1to6dataset")


def boxes(path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        a = line.split()
        if len(a) == 5:
            out.append((int(a[0]), *map(float, a[1:])))
    return out


train_by_hash = {}
for p in (root / "images/train").glob("*.jpg"):
    train_by_hash[hashlib.md5(p.read_bytes()).hexdigest()] = p.stem

dup = []
for p in (root / "images/test").glob("*.jpg"):
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in train_by_hash:
        dup.append((p.stem, train_by_hash[h]))

print("duplicate test images:", len(dup))
mismatch = []
for test_name, train_name in dup:
    tb = boxes(root / "labels/test" / (test_name + ".txt"))
    rb = boxes(root / "labels/train" / (train_name + ".txt"))
    # match boxes by center distance
    used = set()
    classes = []
    for c, x, y, w, h in tb:
        best, bi = 1e9, -1
        for i, (c2, x2, y2, w2, h2) in enumerate(rb):
            if i in used:
                continue
            d = math.hypot(x - x2, y - y2)
            if d < best:
                best, bi = d, i
        if bi >= 0:
            used.add(bi)
            classes.append((c, rb[bi][0]))
    same = sum(1 for a, b in classes if a == b)
    if same < len(classes):
        mismatch.append((test_name, train_name, classes))
print("label-mismatch duplicate images:", len(mismatch))
counter = collections.Counter()
for _, _, classes in mismatch:
    for a, b in classes:
        if a != b:
            counter[(a, b)] += 1
print("mismatched class pairs (test, train):", dict(counter))
for item in mismatch[:8]:
    print(item[0], item[1], item[2])
