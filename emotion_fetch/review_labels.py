"""Flip through auto-labeled previews and delete the bad ones.
Run from the repo root after autolabel.py --preview:   python scripts/review_labels.py
Keys: [space]/[k] keep, go next   [d] delete this image+label   [b] back   [q] quit
Prints per-class counts at the end so you can see if any item is under-represented.
"""
import collections
import pathlib

import cv2
import yaml

root = pathlib.Path("data/yolo")
names = yaml.safe_load(open(root / "dataset.yaml"))["names"]
previews = sorted((root / "preview").glob("*.jpg"))
deleted, i = 0, 0

while 0 <= i < len(previews):
    p = previews[i]
    img = cv2.imread(str(p))
    cv2.putText(img, f"{i + 1}/{len(previews)}  space=keep  d=delete  b=back  q=quit",
                (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("review", img)
    k = cv2.waitKey(0) & 0xFF
    if k == ord("q"):
        break
    elif k == ord("b"):
        i = max(0, i - 1)
    elif k == ord("d"):
        for split in ("train", "val"):
            (root / f"images/{split}/{p.name}").unlink(missing_ok=True)
            (root / f"labels/{split}/{p.stem}.txt").unlink(missing_ok=True)
        p.unlink()
        previews.pop(i)
        deleted += 1
    else:
        i += 1

cv2.destroyAllWindows()
counts = collections.Counter()
for f in (root / "labels").glob("*/*.txt"):
    for line in f.read_text().split("\n"):
        if line.strip():
            counts[int(line.split()[0])] += 1
print(f"Deleted {deleted} images.")
for c, n in sorted(counts.items()):
    print(f"  {names[c]}: {n} labels")
