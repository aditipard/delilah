"""Live ArUco check: where does the robot's camera think the tag is?

Shows the base camera feed with the ArUco tag outlined, and prints the tag
centre in the ARM-BASE frame (x = forward from the arm, y = to the robot's
left), in centimetres, computed two ways:

  plane : pixel at the tag centre -> ray -> table plane (table_z).
          This is exactly how vision_node turns a detection into a position,
          so this is the number that tells you how far off item positions are.
  pnp   : full 3D pose of the tag from its size and corners (independent check).

Place the tag flat on the table, measure its centre with a ruler from the
arm-base origin, and compare. If they differ, the camera calibration
(emotion_fetch/config/calib.yaml) is off by that much.

Run (system running in another terminal, or at least the camera node):
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    ~/miniconda3/envs/vision/bin/python aruco_check.py
Press q in the window (or Ctrl+C) to quit.
"""

import argparse
import sys
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

EF = "/home/team5/backups for Movement Delihkajsa/Delilah_Project/emotion_fetch"
sys.path.insert(0, EF)
from emotion_fetch.projection import load_calib, pixel_to_base  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=f"{EF}/config/calib.yaml")
    ap.add_argument("--topic", default="/image_raw")
    ap.add_argument("--marker-len", type=float, default=0.08,
                    help="side of the BLACK square in metres (calibration used ~0.08)")
    ap.add_argument("--marker-id", type=int, default=0)
    args = ap.parse_args()

    K, dist, T_bc, table_z = load_calib(args.calib)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    h = args.marker_len / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    hist = deque(maxlen=15)
    bridge = CvBridge()
    frame_count = [0]

    rclpy.init()
    node = rclpy.create_node("aruco_check")

    def on_image(msg):
        img = bridge.imgmsg_to_cv2(msg, "bgr8")
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        lines = []
        if ids is not None and args.marker_id in ids.flatten():
            c = corners[list(ids.flatten()).index(args.marker_id)].reshape(4, 2).astype(np.float64)
            cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 2)
            # True centre = where the diagonals cross (a plain corner average is
            # biased toward the near edge when the camera looks this shallow).
            p0, p1, p2, p3 = c
            d1, d2 = p2 - p0, p3 - p1
            s = np.cross(p1 - p0, d2) / np.cross(d1, d2)
            u, v = p0 + s * d1
            cv2.circle(img, (int(u), int(v)), 4, (0, 0, 255), -1)

            plane = pixel_to_base(u, v, K, dist, T_bc, table_z)
            ok, rvec, tvec = cv2.solvePnP(obj, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            pnp = (T_bc @ np.append(tvec.ravel(), 1.0))[:3] if ok else None
            if ok:
                cv2.drawFrameAxes(img, K, dist, rvec, tvec, args.marker_len * 0.6, 2)
            if plane is not None:
                hist.append(plane[:2])
                avg = np.mean(hist, axis=0) * 100
                lines.append(f"plane: x={avg[0]:.1f} cm  y={avg[1]:+.1f} cm  (avg {len(hist)})")
            if pnp is not None:
                lines.append(f"pnp:   x={pnp[0]*100:.1f} cm  y={pnp[1]*100:+.1f} cm  "
                             f"z={pnp[2]*100:+.1f} cm (table {table_z*100:+.1f})")
                lines.append(f"distance camera->tag: {np.linalg.norm(tvec)*100:.1f} cm")
        else:
            hist.clear()
            lines.append(f"tag id {args.marker_id} (DICT_4X4_50) not seen")

        for i, t in enumerate(lines):
            cv2.putText(img, t, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, t, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        frame_count[0] += 1
        if frame_count[0] % 10 == 0:
            print(" | ".join(lines), flush=True)
        cv2.imshow("aruco_check (q to quit)", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt

    node.create_subscription(Image, args.topic, on_image, 1)
    print(f"Listening on {args.topic}. x = forward from arm base, y = robot's left.", flush=True)

    def no_images():
        if frame_count[0] == 0:
            print(f"No images on {args.topic} yet. Is the camera running "
                  "(./run_delilah.sh in Terminal 1)? The window opens with the first image.",
                  flush=True)
    node.create_timer(5.0, no_images)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
