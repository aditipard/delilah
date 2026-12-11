"""Verify a calibration (config/calib.yaml) against reality before trusting it.

A) See it: overlay the arm-base grid on the live camera and click points to read their coordinates.
     python scripts/check_projection.py --calib config/calib.yaml --source 0
   * Lines are every 5 cm on the table plane; x grows away from the robot, y to the robot's LEFT.
     Labels show metres. Lay a ruler/tape on the table: its ticks should follow the grid.
   * Left-click: prints the arm-base (x, y) of that pixel at the table plane (+ --height, e.g. an item's
     centre height). Compare with a tape measure from the arm base.
   * Keys: space = freeze/unfreeze the frame, g = grid on/off, q = quit.
   (Use --image frame.png instead of --source to work on a saved frame.)

B) Independent test with a SECOND marker (best check): put marker id 1 somewhere else on the table, measure its
   centre in the arm-base frame, then:
     python scripts/check_projection.py --calib config/calib.yaml --image frame.png \
         --marker-len 0.08 --marker-id 1 --expect-xyz 0.40 0.10 0.0
   Prints the error in millimetres. Under ~10 mm is good enough to grasp small items.
"""
import argparse
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from emotion_fetch.emotion_fetch.projection import _detect, load_calib, pixel_to_base  # noqa: E402


def base_to_pixel(pts_base, K, dist, T_base_cam):
    """Project (N,3) base-frame points to pixels. Returns (pixels (N,2), depth (N,))."""
    T_cb = np.linalg.inv(T_base_cam)
    pc = (T_cb[:3, :3] @ np.asarray(pts_base, float).T).T + T_cb[:3, 3]
    px, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, dist)
    return px.reshape(-1, 2), pc[:, 2]


def draw_grid(img, K, dist, T, z, x_range=(0.05, 0.65), y_range=(-0.35, 0.35), step=0.05):
    out = img.copy()
    H, W = out.shape[:2]
    xs = np.round(np.arange(x_range[0], x_range[1] + 1e-9, step), 3)
    ys = np.round(np.arange(y_range[0], y_range[1] + 1e-9, step), 3)

    def segment(p0, p1, color, th):
        pts = np.linspace(p0, p1, 24)
        px, depth = base_to_pixel(pts, K, dist, T)
        ok = depth > 0.02
        for a, b, oa, ob in zip(px[:-1], px[1:], ok[:-1], ok[1:]):
            if oa and ob and np.all(np.abs(a) < 5000) and np.all(np.abs(b) < 5000):
                cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), color, th, cv2.LINE_AA)

    for x in xs:
        major = abs(x * 10 - round(x * 10)) < 1e-6  # every 10 cm
        segment([x, ys[0], z], [x, ys[-1], z], (0, 255, 255) if major else (0, 140, 140), 1)
        if major:
            p, d = base_to_pixel([[x, 0.0, z]], K, dist, T)
            if d[0] > 0 and 0 <= p[0, 0] < W and 0 <= p[0, 1] < H:
                cv2.putText(out, f"x={x:.1f}", (int(p[0, 0]) + 4, int(p[0, 1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for y in ys:
        major = abs(y * 10 - round(y * 10)) < 1e-6
        segment([xs[0], y, z], [xs[-1], y, z], (255, 255, 0) if major else (140, 140, 0), 1)
        if major:
            p, d = base_to_pixel([[xs[0] + 0.1, y, z]], K, dist, T)
            if d[0] > 0 and 0 <= p[0, 0] < W and 0 <= p[0, 1] < H:
                cv2.putText(out, f"y={y + 0.0:+.1f}", (int(p[0, 0]) + 4, int(p[0, 1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return out


def diagonal_center(c):
    """Centre of a (projected) square = intersection of its diagonals."""
    def cross2(a, b):  # 2-D cross product (np.cross no longer accepts 2-D vectors in NumPy 2)
        return a[0] * b[1] - a[1] * b[0]

    p, r = c[0], c[2] - c[0]
    q, s = c[1], c[3] - c[1]
    t = cross2(q - p, s) / cross2(r, s)
    return p + t * r


def marker_check(args, K, dist, T, table_z):
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Cannot read {args.image}")
    r = _detect(img, K, dist, args.marker_len, args.marker_id, args.dict)
    if r is None:
        sys.exit(f"Marker id {args.marker_id} not found in {args.image} (dictionary {args.dict}).")
    u, v = diagonal_center(r[1])
    ex, ey, ez = args.expect_xyz
    p = pixel_to_base(u, v, K, dist, T, ez)
    if p is None:
        sys.exit("Marker centre ray does not hit the plane (check calibration).")
    err = np.array([p[0] - ex, p[1] - ey]) * 1000
    print(f"Marker {args.marker_id} centre pixel ({u:.1f}, {v:.1f})")
    print(f"  measured by you : x={ex:.3f}  y={ey:.3f}  z={ez:.3f}")
    print(f"  projected       : x={p[0]:.3f}  y={p[1]:.3f}")
    print(f"  error           : dx={err[0]:+.1f} mm  dy={err[1]:+.1f} mm  |e|={np.linalg.norm(err):.1f} mm")
    return float(np.linalg.norm(err))


def interactive(args, K, dist, T, table_z):
    plane_z = table_z + args.height
    cap = None
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Cannot read {args.image}")
    else:
        cap = cv2.VideoCapture(int(args.source), cv2.CAP_V4L2) if args.source.isdigit() else cv2.VideoCapture(args.source)
        if not cap.isOpened():
            sys.exit(f"Could not open camera {args.source}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height_px)
        frame = None
    state = {"frozen": False, "grid": True, "marks": []}
    win = "check_projection"

    def on_mouse(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            p = pixel_to_base(u, v, K, dist, T, plane_z)
            if p is None:
                print(f"pixel ({u}, {v}): ray does not hit the plane")
            else:
                state["marks"].append((u, v, p))
                print(f"pixel ({u:4d},{v:4d}) -> arm-base  x={p[0]:.3f} m  y={p[1]:.3f} m   (plane z={plane_z:.3f})")

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        if cap is not None and not state["frozen"]:
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
            continue
        vis = draw_grid(frame, K, dist, T, plane_z) if state["grid"] else frame.copy()
        for u, v, p in state["marks"][-6:]:
            cv2.circle(vis, (u, v), 5, (0, 0, 255), -1)
            cv2.putText(vis, f"({p[0]:.3f},{p[1]:.3f})", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            state["frozen"] = not state["frozen"]
        elif k == ord("g"):
            state["grid"] = not state["grid"]
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default="config/calib.yaml")
    ap.add_argument("--image", default=None, help="saved frame (otherwise a live camera is used)")
    ap.add_argument("--source", default="0", help="camera index when no --image")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height-px", dest="height_px", type=int, default=480)
    ap.add_argument("--height", type=float, default=0.0, help="click-mode plane height above the table (m)")
    ap.add_argument("--marker-len", type=float, default=None)
    ap.add_argument("--marker-id", type=int, default=1)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--expect-xyz", type=float, nargs=3, default=None)
    args = ap.parse_args(argv)
    K, dist, T, table_z = load_calib(args.calib)

    if args.expect_xyz is not None:
        if args.image is None or args.marker_len is None:
            sys.exit("--expect-xyz needs --image and --marker-len")
        return marker_check(args, K, dist, T, table_z)
    return interactive(args, K, dist, T, table_z)


if __name__ == "__main__":
    main()
