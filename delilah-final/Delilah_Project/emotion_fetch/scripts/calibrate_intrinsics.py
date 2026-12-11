"""Camera intrinsics (K, distortion) from a printed checkerboard -> config/intrinsics.yaml.

Print page 2 of calibration_sheet.pdf at 100% / "actual size" (20 mm squares, 9x6 inner corners), stick it flat on
something rigid, measure one square with a ruler, and pass it as --square-mm.

Live capture (keys: s = save a view when the corners are found, c = compute, q = quit):
    python scripts/calibrate_intrinsics.py --source 0 --square-mm 20
Offline, from saved frames (this is how to recompute after deleting bad views):
    python scripts/calibrate_intrinsics.py --images "data/intrinsics/*.png" --square-mm 20

What it does for you:
  * drops outlier views (blurred / bent board / moved while saving) and tells you which ones;
  * with --model auto (default) tries radial2 (k1,k2), radial3 (k1,k2,k3) and full (5 params) and keeps the simplest
    one that predicts HELD-OUT views about as well as the best: a model that only fits the views it was trained on
    is rejected. This is what protects you from over-fitted distortion terms;
  * checks that the distortion model is valid over the whole image.
Take 25+ views: tilt the board, move it to every corner and edge of the image, close and far, keep it sharp and still.
Use the SAME camera and resolution (640x480) you use for capture.py and the vision node.
"""
import argparse
import glob
import pathlib
import sys

import cv2
import numpy as np
import yaml

MODELS = {
    "radial2": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,   # k1, k2
    "radial3": cv2.CALIB_ZERO_TANGENT_DIST,                       # k1, k2, k3
    "full": 0,                                                    # k1, k2, p1, p2, k3
}


def find_corners(gray, pattern):
    ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))


def board_points(pattern, square_m):
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    return objp


def compute(corner_list, size, pattern, square_m, model="radial2"):
    objp = board_points(pattern, square_m)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([objp] * len(corner_list), corner_list, size, None, None,
                                                     flags=MODELS[model])
    per_view = []
    for c, rv, tv in zip(corner_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - c.reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, dist.ravel()[:5], per_view


def fit(corner_list, size, pattern, square_m, model, prune=True):
    """Fit, dropping outlier views (error > max(2 x median, 0.6 px)); never drops below 75% of the views or 10 views."""
    idx = list(range(len(corner_list)))
    for _ in range(3):
        rms, K, dist, pv = compute([corner_list[i] for i in idx], size, pattern, square_m, model)
        if not prune:
            break
        thr = max(2.0 * float(np.median(pv)), 0.6)
        bad = [j for j, e in enumerate(pv) if e > thr]
        if not bad or len(idx) - len(bad) < max(10, int(0.75 * len(corner_list))):
            break
        idx = [i for j, i in enumerate(idx) if j not in set(bad)]
    return rms, K, dist, pv, idx


def heldout_error(objp, corners, K, dist):
    """Reprojection RMS of ONE view the calibration never saw (pose solved with the intrinsics held fixed)."""
    ok, rv, tv = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return float("nan")
    proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))


def cross_validate(corner_list, size, pattern, square_m, model, folds=5, prune=True):
    n = len(corner_list)
    order = np.random.default_rng(0).permutation(n)
    objp, errs = board_points(pattern, square_m), []
    for f in range(folds):
        test = set(order[f::folds].tolist())
        train = [corner_list[i] for i in range(n) if i not in test]
        if len(train) < 8:
            return None
        try:
            _, K, dist, _, _ = fit(train, size, pattern, square_m, model, prune)
        except cv2.error:
            return None
        errs += [heldout_error(objp, corner_list[i], K, dist) for i in test]
    errs = np.array([e for e in errs if np.isfinite(e)])
    return float(np.median(errs)), float(np.mean(errs))


def check_model(K, dist, size):
    """Is the distortion model usable over the WHOLE image? Returns dict with r_fold (None = fine), r_max, bad, total."""
    W, H = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    rmax = max(np.hypot(x, y) for x in ((0 - cx) / fx, (W - cx) / fx) for y in ((0 - cy) / fy, (H - cy) / fy))
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    r = np.linspace(1e-3, rmax, 1000)
    rd = r * (1 + k1 * r ** 2 + k2 * r ** 4 + k3 * r ** 6)   # radial mapping must keep increasing
    idx = np.where(np.diff(rd) <= 0)[0]
    r_fold = float(r[idx[0]]) if len(idx) else None
    us, vs = np.meshgrid(np.linspace(2, W - 2, 15), np.linspace(2, H - 2, 12))
    pts = np.stack([us.ravel(), vs.ravel()], 1).reshape(-1, 1, 2).astype(np.float64)
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-10)
    und = cv2.undistortPoints(pts, K, np.asarray(dist, float), None, None, None, crit).reshape(-1, 2)
    back, _ = cv2.projectPoints(np.concatenate([und, np.ones((len(und), 1))], 1), np.zeros(3), np.zeros(3), K,
                                np.asarray(dist, float))
    err = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
    return {"r_fold": r_fold, "r_max": float(rmax), "bad": int((err > 1.0).sum()), "total": len(err)}


def save(path, K, dist, size, rms):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"K": K.tolist(), "dist": [float(d) for d in dist], "size": [int(size[0]), int(size[1])],
                    "rms_reprojection_px": float(rms)}, open(path, "w"))


def calibrate(corner_list, names, size, pattern, square_m, model, prune, out, folds=5):
    n = len(corner_list)
    if n < 5:
        sys.exit(f"Only {n} usable views; need at least 5 (ideally 25+).")
    candidates = list(MODELS) if model == "auto" else [model]
    if model == "auto" and n < 12:
        print("Fewer than 12 views: skipping model comparison, using radial2 (k1, k2).")
        candidates = ["radial2"]

    rows = {}
    for m in candidates:
        try:
            rms, K, dist, pv, idx = fit(corner_list, size, pattern, square_m, m, prune)
        except cv2.error as e:
            print(f"  {m}: calibration failed ({e})")
            continue
        chk = check_model(K, dist, size)
        valid = chk["r_fold"] is None and chk["bad"] == 0
        cv_ = cross_validate(corner_list, size, pattern, square_m, m, folds, prune) if len(candidates) > 1 else None
        rows[m] = dict(rms=rms, K=K, dist=dist, pv=pv, idx=idx, chk=chk, valid=valid, cv=cv_)
    if not rows:
        sys.exit("Calibration failed for every model. Check the views.")

    if len(rows) > 1:
        print("\nmodel      fit RMS   held-out median/mean   fx     valid over whole image")
        for m, r in rows.items():
            cvs = f"{r['cv'][0]:.3f} / {r['cv'][1]:.3f}" if r["cv"] else "n/a"
            print(f"  {m:8s} {r['rms']:7.3f}   {cvs:>19s}   {r['K'][0, 0]:6.1f}   {'yes' if r['valid'] else 'NO'}")
        usable = {m: r for m, r in rows.items() if r["valid"] and r["cv"]}
        if usable:
            best = min(r["cv"][0] for r in usable.values())
            # simplest model whose held-out error is within 10% of the best
            chosen = next(m for m in MODELS if m in usable and usable[m]["cv"][0] <= 1.10 * best)
        else:
            chosen = next(iter(rows))
            print("WARNING: no model passed every check; using the first one. Take more edge/corner views.")
        print(f"-> chose '{chosen}' (simplest model within 10% of the best held-out error)")
    else:
        chosen = next(iter(rows))
    r = rows[chosen]

    dropped = sorted(set(range(n)) - set(r["idx"]))
    print(f"\n{len(r['idx'])}/{n} views used. RMS reprojection error: {r['rms']:.3f} px "
          f"(below ~0.5 is good, above ~1.0 retake views)")
    if dropped:
        print("Dropped outlier views: " + ", ".join(names[i] for i in dropped) +
              "  (look at them; blur, glare or a bent board are the usual causes)")
    K, dist = r["K"], r["dist"]
    print(f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}  dist={np.round(dist, 4)}")
    kept_err = [(names[i], e) for i, e in zip(r["idx"], r["pv"])]
    print("Worst remaining views: " + ", ".join(f"{nm}: {e:.2f}" for nm, e in sorted(kept_err, key=lambda t: -t[1])[:3]))
    if abs(K[0, 0] / K[1, 1] - 1) > 0.03:
        print("WARNING: fx and fy differ by more than 3%; the board may be bent or views too similar.")
    if len(r["idx"]) < 20:
        print("NOTE: fewer than 20 usable views; more views (especially at the image edges) make this more reliable.")
    chk = r["chk"]
    if chk["r_fold"] is not None or chk["bad"] > 0:
        print(f"WARNING: the distortion model is NOT valid over the whole image (folds at radius {chk['r_fold']} while the "
              f"corners reach {chk['r_max']:.2f}; {chk['bad']}/{chk['total']} test points fail).")
        print("  -> Take more views with the board at the image EDGES and CORNERS.")
    else:
        print(f"Distortion model check: OK over the whole image (0/{chk['total']} test points fail).")
    save(out, K, dist, size, r["rms"])
    print("Wrote", out)
    return r["rms"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None, help="camera index for live capture")
    ap.add_argument("--images", default=None, help="glob of saved frames for offline mode")
    ap.add_argument("--cols", type=int, default=9, help="inner corners along the long side")
    ap.add_argument("--rows", type=int, default=6, help="inner corners along the short side")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--save-dir", default="data/intrinsics")
    ap.add_argument("--out", default="config/intrinsics.yaml")
    ap.add_argument("--model", default="auto", choices=["auto", *MODELS], help="distortion model (default: auto)")
    ap.add_argument("--no-prune", action="store_true", help="keep every view, even outliers")
    a = ap.parse_args(argv)
    pattern, sq, prune = (a.cols, a.rows), a.square_mm / 1000.0, not a.no_prune

    corner_list, names, size = [], [], None
    if a.images:
        for p in sorted(glob.glob(a.images)):
            img = cv2.imread(p)
            if img is None:
                continue
            s = (img.shape[1], img.shape[0])
            if size is not None and s != size:
                sys.exit(f"{p} has size {s}, expected {size}: all frames must share one resolution.")
            size = s
            c = find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pattern)
            if c is None:
                print("  no board found in", p)
            else:
                corner_list.append(c)
                names.append(pathlib.Path(p).name)
        return calibrate(corner_list, names, size, pattern, sq, a.model, prune, a.out)

    if a.source is None:
        sys.exit("Give --source (live) or --images (offline).")
    cap = cv2.VideoCapture(int(a.source), cv2.CAP_V4L2) if a.source.isdigit() else cv2.VideoCapture(a.source)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {a.source}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # same format capture.py uses
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print(f"Camera opened at {got[0]}x{got[1]}")
    if got != (a.width, a.height):
        print(f"WARNING: asked for {a.width}x{a.height} but the camera gave {got[0]}x{got[1]}. "
              "Intrinsics are only valid at the resolution they were measured at.")
    save_dir = pathlib.Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        size = (frame.shape[1], frame.shape[0])
        c = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern)
        vis = frame.copy()
        if c is not None:
            cv2.drawChessboardCorners(vis, pattern, c, True)
        cv2.putText(vis, f"views={len(corner_list)} board={'FOUND' if c is not None else 'no'}  s=save c=compute q=quit",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow("intrinsics", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s") and c is not None:
            name = f"view_{len(corner_list):02d}.png"
            cv2.imwrite(str(save_dir / name), frame)
            corner_list.append(c)
            names.append(name)
        elif k == ord("c") and len(corner_list) >= 5:
            cap.release()
            cv2.destroyAllWindows()
            return calibrate(corner_list, names, size, pattern, sq, a.model, prune, a.out)
        elif k == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
