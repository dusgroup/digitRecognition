from pathlib import Path
import hashlib

root = Path(r"D:\deepseek\num1to6dataset")
train_hashes = {hashlib.md5(p.read_bytes()).hexdigest() for p in (root / "images/train").glob("*.jpg")}
paths = []
for p in sorted((root / "images/test").glob("*.jpg")):
    if not (root / "labels/test" / (p.stem + ".txt")).exists():
        continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h not in train_hashes:
        paths.append(str(p.resolve()))
(root / "test_unique.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
print("unique labelled test images:", len(paths))
