"""Auto-label raw images with OWLv2 (open-vocabulary detector) -> YOLO dataset.

Assumes at most one instance of each item per image (true for this project).
ALWAYS eyeball the previews (--preview) and delete/fix bad labels before training.
Runs on CPU but is slow (a few seconds/image); fine as a one-off offline step.
"""
import argparse
import pathlib
import random
import shutil

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL_ID = "google/owlv2-base-patch16-ensemble"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--items", default="config/items.yaml")
    ap.add_argument("--thresh", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-area", type=float, default=0.6, help="drop boxes bigger than this fraction of the image")
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    items = yaml.safe_load(open(args.items))["items"]
    names = list(items.keys())
    prompts = [items[n]["prompt"] for n in names]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    out = pathlib.Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "preview"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    paths = sorted(pathlib.Path(args.images).glob("*.jpg"))
    random.Random(0).shuffle(paths)
    n_val = int(len(paths) * args.val_frac)
    skipped = 0

    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        w, h = img.size
        inputs = processor(text=[prompts], images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        side = max(w, h)  # OWLv2 pads to a square (bottom/right)
        res = processor.post_process_grounded_object_detection(
            outputs=outputs, threshold=args.thresh,
            target_sizes=torch.tensor([[side, side]], device=device))[0]

        best = {}  # class idx -> (score, box)
        for box, score, lab in zip(res["boxes"], res["scores"], res["labels"]):
            c, s = int(lab), float(score)
            x1, y1, x2, y2 = [float(v) for v in box]
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 - x1 < 4 or y2 - y1 < 4 or (x2 - x1) * (y2 - y1) > args.max_area * w * h:
                continue
            if c not in best or s > best[c][0]:
                best[c] = (s, (x1, y1, x2, y2))

        if not best:
            skipped += 1
            continue

        split = "val" if i < n_val else "train"
        lines = []
        for c, (s, (x1, y1, x2, y2)) in best.items():
            lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        shutil.copy(p, out / f"images/{split}/{p.name}")
        (out / f"labels/{split}/{p.stem}.txt").write_text("\n".join(lines) + "\n")

        if args.preview:
            vis = cv2.imread(str(p))
            for c, (s, (x1, y1, x2, y2)) in best.items():
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(vis, f"{names[c]} {s:.2f}", (int(x1), max(15, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imwrite(str(out / f"preview/{p.name}"), vis)
        print(f"[{i + 1}/{len(paths)}] {p.name}: {[names[c] for c in best]}")

    ds = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
          "names": {i: n for i, n in enumerate(names)}}
    yaml.safe_dump(ds, open(out / "dataset.yaml", "w"))
    print(f"Done. {skipped} images had no detections and were skipped. Review {out}/preview !")


if __name__ == "__main__":
    main()
