"""Hand-label (or fix) ONE class in the YOLO dataset, with optional model assistance.

Built for the Reese's cup: the auto-labeler missed it often, so the model rarely saw it.
Every other class's labels are left untouched. Assumes at most one box per class per image.

Usage (from the repo root, with a display, e.g. on the Beelink's own monitor):
    python scripts/label_class.py --weights runs/detect/emotion_items-2/weights/best.pt --fast
    python scripts/label_class.py                      # no model: you review/draw everything

Keys:
    y        accept the yellow proposal (needs --weights)
    b        draw a box yourself: click-drag, then ENTER (or SPACE) to confirm, c to cancel
    d        delete the existing box of this class on this image
    space/n  keep this image as it is, go to the next one
    u        undo the previous image
    q        quit (progress is saved; run again to resume)

Colors: red = existing label of the class, yellow = model proposal, green = other classes.
--fast shows only images that already have a label of this class (to verify) or where the
model sees one that is not labeled, so you do not click through hundreds of empty frames.
"""
import argparse
import pathlib
import sys

import cv2
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png"}


# ---------- label file helpers ----------
def read_labels(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return rows


def write_labels(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows))


def row_to_xyxy(row, W, H):
    _, cx, cy, w, h = row
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def xyxy_to_row(cls, x1, y1, x2, y2, W, H):
    x1, x2 = sorted((min(max(x1, 0), W), min(max(x2, 0), W)))
    y1, y2 = sorted((min(max(y1, 0), H), min(max(y2, 0), H)))
    return (cls, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


# ---------- model proposals ----------
def load_model(weights):
    from ultralytics import YOLO  # imported lazily so the tool works without it
    return YOLO(weights)


def propose(model, img_path, cls_id, conf):
    """Best box of the class as (row, confidence), or None."""
    r = model.predict(str(img_path), conf=conf, verbose=False)[0]
    best = None
    for b in r.boxes:
        if int(b.cls) == cls_id and (best is None or float(b.conf) > best[1]):
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            best = ((x1, y1, x2, y2), float(b.conf))
    if best is None:
        return None
    H, W = r.orig_shape
    return xyxy_to_row(cls_id, *best[0], W, H), best[1]


# ---------- display ----------
def render(img, rows, cls_id, names, prop, header, max_dim):
    H, W = img.shape[:2]
    s = min(1.0, max_dim / max(W, H))
    vis = cv2.resize(img, (int(W * s), int(H * s))) if s < 1 else img.copy()
    for row in rows:
        x1, y1, x2, y2 = [int(v * s) for v in row_to_xyxy(row, W, H)]
        is_cls = row[0] == cls_id
        color, th = ((0, 0, 255), 3) if is_cls else ((0, 200, 0), 1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, th)
        cv2.putText(vis, names.get(row[0], str(row[0])), (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if prop is not None:
        prow, pconf = prop
        x1, y1, x2, y2 = [int(v * s) for v in row_to_xyxy(prow, W, H)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 3)
        cv2.putText(vis, f"proposal {pconf:.2f}", (x1, min(vis.shape[0] - 6, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(vis, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis, s


# ---------- main ----------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/yolo", help="folder containing images/, labels/, dataset.yaml")
    ap.add_argument("--cls", default="reeses", help="class name to label")
    ap.add_argument("--weights", default=None, help="trained .pt for proposals (optional)")
    ap.add_argument("--conf", type=float, default=0.05, help="proposal confidence floor (low on purpose)")
    ap.add_argument("--fast", action="store_true", help="only show images with a label or a proposal (needs --weights)")
    ap.add_argument("--max-dim", type=int, default=1100, help="largest side of the shown image")
    args = ap.parse_args(argv)

    root = pathlib.Path(args.dataset)
    names = yaml.safe_load(open(root / "dataset.yaml"))["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    inv = {v: k for k, v in names.items()}
    if args.cls not in inv:
        sys.exit(f"Class '{args.cls}' not in {list(inv)}")
    cid = inv[args.cls]
    if args.fast and not args.weights:
        sys.exit("--fast needs --weights (it uses the model to decide which images are worth showing)")

    items = []
    for split in ("train", "val"):
        for ip in sorted((root / "images" / split).glob("*")):
            if ip.suffix.lower() in IMG_EXT:
                items.append((f"{split}/{ip.name}", ip, root / "labels" / split / (ip.stem + ".txt")))
    if not items:
        sys.exit(f"No images found under {root}/images/. Is --dataset right?")

    prog_file = root / f".reviewed_{args.cls}.txt"
    reviewed = set(prog_file.read_text().split()) if prog_file.exists() else set()

    model = load_model(args.weights) if args.weights else None
    todo, proposals = [], {}
    for n, (key, ip, lp) in enumerate(items, 1):
        if key in reviewed:
            continue
        has = any(r[0] == cid for r in read_labels(lp))
        if model is not None and not has:
            p = propose(model, ip, cid, args.conf)
            if p is not None:
                proposals[key] = p
            if n % 50 == 0:
                print(f"  proposals: {n}/{len(items)}")
        if args.fast and not has and key not in proposals:
            continue
        todo.append((key, ip, lp))

    print(f"{len(items)} images, {len(reviewed)} already reviewed, {len(todo)} to show.")
    if not todo:
        print("Nothing left to review.")
    win = "label_class"
    history = []  # (index, key, previous rows)
    i = 0
    changed = 0

    while 0 <= i < len(todo):
        key, ip, lp = todo[i]
        img = cv2.imread(str(ip))
        if img is None:
            i += 1
            continue
        H, W = img.shape[:2]
        rows = read_labels(lp)
        prop = proposals.get(key) if not any(r[0] == cid for r in rows) else None
        header = (f"{i + 1}/{len(todo)} {key}   y=accept  b=draw  d=delete  space=keep  u=undo  q=quit")
        vis, s = render(img, rows, cid, names, prop, header, args.max_dim)
        cv2.imshow(win, vis)
        k = cv2.waitKey(0) & 0xFF

        new_rows = None
        if k == ord("q"):
            break
        elif k == ord("u"):
            if history:
                j, hkey, old = history.pop()
                write_labels(todo[j][2], old)
                reviewed.discard(hkey)
                prog_file.write_text("".join(f"{r}\n" for r in sorted(reviewed)))
                i = j
            continue
        elif k == ord("y") and prop is not None:
            new_rows = [r for r in rows if r[0] != cid] + [prop[0]]
        elif k == ord("b"):
            x, y, w, h = cv2.selectROI(win, vis, showCrosshair=True, fromCenter=False)
            if w > 2 and h > 2:
                new_rows = [r for r in rows if r[0] != cid] + [
                    xyxy_to_row(cid, x / s, y / s, (x + w) / s, (y + h) / s, W, H)]
            else:
                continue  # cancelled: show the same image again
        elif k == ord("d"):
            new_rows = [r for r in rows if r[0] != cid]
        elif k in (ord(" "), ord("n")):
            new_rows = rows
        else:
            continue  # unknown key: ignore

        history.append((i, key, rows))
        if new_rows != rows:
            write_labels(lp, new_rows)
            changed += 1
        reviewed.add(key)
        with open(prog_file, "a") as f:
            f.write(key + "\n")
        i += 1

    cv2.destroyAllWindows()

    total, imgs_with = 0, 0
    for _, _, lp in items:
        n = sum(1 for r in read_labels(lp) if r[0] == cid)
        total += n
        imgs_with += n > 0
    print(f"Changed {changed} label files this session.")
    print(f"'{args.cls}' now has {total} boxes across {imgs_with} images "
          f"(dataset has {len(items)} images).")


if __name__ == "__main__":
    main()
