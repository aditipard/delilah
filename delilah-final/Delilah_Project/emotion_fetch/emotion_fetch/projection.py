"""Pixel -> arm-base-frame projection using a known table plane.

Why this works without a depth camera: the base camera is rigidly mounted relative
to the arm base, so its extrinsics (T_base_cam) are constant. Calibrate once with an
ArUco marker lying flat on the table at a *measured* pose in the arm-base frame.
After that, any pixel on the table is a ray that intersects the plane z = table_z.

Needs OpenCV >= 4.7 (cv2.aruco.ArucoDetector).

Calibrate (several frames are averaged, which removes most of the pixel noise):
  python -m emotion_fetch.projection --image data/calib/*.png --intrinsics config/intrinsics.yaml \
      --marker-len 0.08 --marker-id 0 --marker-xyz 0.30 0.0 0.0 --marker-yaw-deg -90 \
      --table-z 0.0 --out config/calib.yaml --debug-image data/calib/debug.png

Frames and conventions (arm-base frame: x forward, y left, z up, like ROS REP-103):
  * The marker lies FACE UP on the table. Its pose is given in the arm-base frame.
  * yaw = 0       -> the marker's printed RIGHT edge points along +x (away from the robot)
  * yaw = -90 deg -> the marker's printed TOP edge points along +x (away from the robot),
                     and its right edge points to the robot's right (-y).  <- easiest to place
intrinsics.yaml: {K: [[fx,0,cx],[0,fy,cy],[0,0,1]], dist: [k1,k2,p1,p2,k3]}  (same resolution as the frames!)
"""
import argparse
import math

import cv2
import numpy as np
import yaml


def load_calib(path):
    c = yaml.safe_load(open(path))
    return (np.array(c["K"], dtype=np.float64), np.array(c["dist"], dtype=np.float64),
            np.array(c["T_base_cam"], dtype=np.float64), float(c["table_z"]))


def pixel_to_base(u, v, K, dist, T_base_cam, plane_z):
    """Intersect the camera ray through pixel (u, v) with the plane z = plane_z (base frame)."""
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-10)  # default is only 5 iterations
    pts = np.array([[[u, v]]], dtype=np.float64)
    try:
        n = cv2.undistortPoints(pts, K, dist, None, None, None, crit)[0, 0]
    except (TypeError, cv2.error):
        n = cv2.undistortPointsIter(pts, K, dist, None, None, crit)[0, 0]
    ray = T_base_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    origin = T_base_cam[:3, 3]
    if abs(ray[2]) < 1e-9:
        return None
    s = (plane_z - origin[2]) / ray[2]
    return None if s <= 0 else origin + s * ray


def _detect(img_bgr, K, dist, marker_len, marker_id, dict_name):
    """Returns (T_cam_marker, corners(4x2), rvec, tvec) or None."""
    aruco = cv2.aruco
    detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, dict_name)),
                                   aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    h = marker_len / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    for c, i in zip(corners, ids.flatten()):
        if int(i) == marker_id:
            c = c.reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                return None
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(rvec)[0]
            T[:3, 3] = tvec.ravel()
            return T, c, rvec, tvec
    return None


def detect_marker_pose(img_bgr, K, dist, marker_len, marker_id, dict_name="DICT_4X4_50"):
    """Returns T_cam_marker (4x4) or None."""
    r = _detect(img_bgr, K, dist, marker_len, marker_id, dict_name)
    return None if r is None else r[0]


def rotation_mean(Rs):
    """Chordal L2 mean of rotation matrices."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def marker_to_base(xyz, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T[:3, 3] = xyz
    return T


def main():
    import glob

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, nargs="+", help="one or more frames (globs ok)")
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--marker-len", type=float, required=True, help="side length of the BLACK square, meters")
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary name, e.g. DICT_5X5_100, DICT_6X6_250")
    ap.add_argument("--marker-xyz", type=float, nargs=3, required=True, help="marker center in the arm-base frame (m)")
    ap.add_argument("--marker-yaw", type=float, default=0.0, help="rotation about z, radians")
    ap.add_argument("--marker-yaw-deg", type=float, default=None, help="same, in degrees (overrides --marker-yaw)")
    ap.add_argument("--table-z", type=float, default=None, help="table height in the base frame; defaults to marker z")
    ap.add_argument("--out", default="config/calib.yaml")
    ap.add_argument("--debug-image", default=None, help="write the first detected frame with axes drawn")
    a = ap.parse_args()

    paths = sorted({p for pat in a.image for p in (glob.glob(pat) or [pat])})
    yaw = math.radians(a.marker_yaw_deg) if a.marker_yaw_deg is not None else a.marker_yaw
    intr = yaml.safe_load(open(a.intrinsics))
    K, dist = np.array(intr["K"], dtype=np.float64), np.array(intr["dist"], dtype=np.float64)
    T_bm = marker_to_base(a.marker_xyz, yaw)

    poses, dbg_done = [], False
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print("  cannot read", p)
            continue
        if "size" in intr and [img.shape[1], img.shape[0]] != list(intr["size"]):
            raise SystemExit(f"{p} is {img.shape[1]}x{img.shape[0]} but the intrinsics are for {intr['size']}. "
                             "Intrinsics only apply at the resolution they were measured at.")
        r = _detect(img, K, dist, a.marker_len, a.marker_id, a.dict)
        if r is None:
            print(f"  marker {a.marker_id} NOT found in {p}")
            continue
        T_cm, corners, rvec, tvec = r
        poses.append(T_bm @ np.linalg.inv(T_cm))
        if a.debug_image and not dbg_done:
            vis = img.copy()
            cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.drawFrameAxes(vis, K, dist, rvec, tvec, a.marker_len * 0.6, 3)  # red=x green=y blue=z
            cv2.imwrite(a.debug_image, vis)
            dbg_done = True

    if not poses:
        raise SystemExit("Marker not found in any image. Check --dict, --marker-id, lighting, and that the "
                         "whole marker with its white border is visible.")
    if len(poses) < max(1, len(paths) // 2):
        print(f"WARNING: marker found in only {len(poses)}/{len(paths)} frames.")

    T_bc = np.eye(4)
    T_bc[:3, :3] = rotation_mean([T[:3, :3] for T in poses])
    T_bc[:3, 3] = np.mean([T[:3, 3] for T in poses], axis=0)
    spread = np.std([T[:3, 3] for T in poses], axis=0) * 1000 if len(poses) > 1 else np.zeros(3)

    table_z = a.table_z if a.table_z is not None else a.marker_xyz[2]
    out = {"K": K.tolist(), "dist": dist.tolist(), "T_base_cam": T_bc.tolist(), "table_z": float(table_z),
           "size": intr.get("size")}
    yaml.safe_dump(out, open(a.out, "w"))

    axis = T_bc[:3, 2]  # optical axis in the base frame
    pitch = math.degrees(math.asin(-axis[2]))
    print(f"Used {len(poses)}/{len(paths)} frames.  Frame-to-frame spread of camera position (mm): {spread.round(1)}")
    print(f"Camera position in base frame (m): {T_bc[:3, 3].round(3)}   height above table plane: "
          f"{T_bc[2, 3] - table_z:.3f} m")
    print(f"Optical axis points {pitch:.0f} deg below horizontal, heading {math.degrees(math.atan2(axis[1], axis[0])):.0f} "
          f"deg from +x.   (Sanity-check these against how the camera is really mounted.)")
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
