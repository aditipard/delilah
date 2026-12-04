"""Pixel -> arm-base-frame projection using a known table plane.

Why this works without a depth camera: the base camera is rigidly mounted relative
to the arm base, so its extrinsics (T_base_cam) are constant. Calibrate once with an
ArUco marker lying flat on the table at a *measured* pose in the arm-base frame.
After that, any pixel on the table is a ray that intersects the plane z = table_z.

Needs OpenCV >= 4.7 (cv2.aruco.ArucoDetector).

Calibrate:
  python -m emotion_fetch.projection --image frame.jpg --intrinsics intrinsics.yaml \
      --marker-len 0.05 --marker-id 0 --marker-xyz 0.25 0.0 0.0 --marker-yaw 0 \
      --table-z 0.0 --out config/calib.yaml
intrinsics.yaml: {K: [[fx,0,cx],[0,fy,cy],[0,0,1]], dist: [k1,k2,p1,p2,k3]}
"""
import argparse

import cv2
import numpy as np
import yaml


def load_calib(path):
    c = yaml.safe_load(open(path))
    return (np.array(c["K"], dtype=np.float64), np.array(c["dist"], dtype=np.float64),
            np.array(c["T_base_cam"], dtype=np.float64), float(c["table_z"]))


def pixel_to_base(u, v, K, dist, T_base_cam, plane_z):
    """Intersect the camera ray through pixel (u, v) with the plane z = plane_z (base frame)."""
    n = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist)[0, 0]
    ray = T_base_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    origin = T_base_cam[:3, 3]
    if abs(ray[2]) < 1e-9:
        return None
    s = (plane_z - origin[2]) / ray[2]
    return None if s <= 0 else origin + s * ray


def detect_marker_pose(img_bgr, K, dist, marker_len, marker_id, dict_name="DICT_4X4_50"):
    """Returns T_cam_marker (4x4) or None."""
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
            ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float64), K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                return None
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(rvec)[0]
            T[:3, 3] = tvec.ravel()
            return T
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--marker-len", type=float, required=True, help="side length in meters")
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--marker-xyz", type=float, nargs=3, required=True,
                    help="marker center in the arm-base frame (m)")
    ap.add_argument("--marker-yaw", type=float, default=0.0, help="rotation about z (rad)")
    ap.add_argument("--table-z", type=float, default=None, help="defaults to marker z")
    ap.add_argument("--out", default="config/calib.yaml")
    a = ap.parse_args()

    intr = yaml.safe_load(open(a.intrinsics))
    K, dist = np.array(intr["K"], dtype=np.float64), np.array(intr["dist"], dtype=np.float64)
    T_cm = detect_marker_pose(cv2.imread(a.image), K, dist, a.marker_len, a.marker_id)
    if T_cm is None:
        raise SystemExit("Marker not found in image.")

    c, s = np.cos(a.marker_yaw), np.sin(a.marker_yaw)
    T_bm = np.eye(4)
    T_bm[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T_bm[:3, 3] = a.marker_xyz
    T_bc = T_bm @ np.linalg.inv(T_cm)

    out = {"K": K.tolist(), "dist": dist.tolist(), "T_base_cam": T_bc.tolist(),
           "table_z": a.table_z if a.table_z is not None else a.marker_xyz[2]}
    yaml.safe_dump(out, open(a.out, "w"))
    print("Camera position in base frame (m):", T_bc[:3, 3].round(3))
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
