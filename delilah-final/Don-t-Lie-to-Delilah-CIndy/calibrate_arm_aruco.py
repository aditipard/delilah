"""Calibrate the arm's joint offsets against the ArUco tag (motors OFF).

Like calibrate_arm.py, but the reference point is the centre of the ArUco tag
lying flat on the table instead of the YOLO-detected Reese's cup. The tag's
position is accurate (checked with a ruler to ~6 mm); the cup detection is
not (a low camera turns small height errors into cm of forward error), and
that error had ended up inside the old joint offsets.

For each touch: lay the tag flat, hands away, Enter (the camera measures the
tag centre), then touch the tip of the gripper's FIXED jaw to the tag centre,
hold still, Enter (the joint angles are recorded). 8-12 touches, spread out.

The fit is written to config/hardware_parameters_aruco.yaml (a COPY). The
real config/hardware_parameters.yaml is not changed.

Run with the system in plan mode (motors off, arm limp) in Terminal 1:
    ./run_delilah.sh --no-speech
Then:
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    cd /home/team5/delilah-final/Don-t-Lie-to-Delilah-CIndy
    ~/miniconda3/envs/vision/bin/python calibrate_arm_aruco.py
Commands at the prompt: Enter = new touch, fit, undo, list, q.
"""

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from scipy.optimize import least_squares
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from calibrate_arm import NAMES, hardware_limits
from kinematics.forward_kinematics import fingertip_position

import sys
EF = "/home/team5/backups for Movement Delihkajsa/Delilah_Project/emotion_fetch"
sys.path.insert(0, EF)
from emotion_fetch.projection import load_calib, pixel_to_base  # noqa: E402

ROOT = Path(__file__).resolve().parent
HW_YAML = ROOT / "config" / "hardware_parameters.yaml"
OUT_YAML = ROOT / "config" / "hardware_parameters_aruco.yaml"
TOUCH_FILE = ROOT / "logs" / "aruco_touches.json"     # loaded at start, saved after every touch
MARKER_ID = 0


def load_touches():
    if not TOUCH_FILE.exists():
        return [], []
    d = json.loads(TOUCH_FILE.read_text())
    return [list(h) for h in d["hardware"]], [list(p) for p in d["points"]]


def save_touches(hardware, points):
    if TOUCH_FILE.exists():
        shutil.copy(TOUCH_FILE, TOUCH_FILE.with_suffix(".json.bak"))
    TOUCH_FILE.write_text(json.dumps({
        "note": "calibrate_arm_aruco.py: hardware joint degrees with the fixed-jaw tip on the "
                "ArUco tag centre, and the camera-measured tag centre (arm_base frame, m)",
        "hardware": [[round(float(v), 2) for v in h] for h in hardware],
        "points": [[round(float(v), 4) for v in p] for p in points]}, indent=1))


class Recorder:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("arm_calibration_aruco")
        self.K, self.dist, self.T_bc, self.table_z = load_calib(f"{EF}/config/calib.yaml")
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        self.bridge = CvBridge()
        self.state, self.tags = None, None
        self.node.create_subscription(Float64MultiArray, "/arm_state", self.on_state, 10)
        self.node.create_subscription(Image, "/image_raw", self.on_image, 1)

    def on_state(self, msg):
        if len(msg.data) == 6:
            self.state = np.array(msg.data, dtype=float)

    def on_image(self, msg):
        if self.tags is None:
            return
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is None or MARKER_ID not in ids.flatten():
            return
        p0, p1, p2, p3 = corners[list(ids.flatten()).index(MARKER_ID)].reshape(4, 2).astype(float)
        d1, d2 = p2 - p0, p3 - p1             # centre = where the diagonals cross
        s = np.cross(p1 - p0, d2) / np.cross(d1, d2)
        u, v = p0 + s * d1
        p = pixel_to_base(u, v, self.K, self.dist, self.T_bc, self.table_z)
        if p is not None:
            self.tags.append(p)

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def measure_tag(self, needed=15, timeout=10.0):
        self.tags = []
        end = time.monotonic() + timeout
        while time.monotonic() < end and len(self.tags) < needed:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        tags, self.tags = np.array(self.tags), None
        if len(tags) < 3:
            return None, None
        return np.median(tags, axis=0), np.std(tags[:, :2], axis=0) * 1000

    def joints(self):
        self.state = None
        end = time.monotonic() + 10.0
        while self.state is None and time.monotonic() < end:
            self.spin(0.2)
        if self.state is None:
            raise RuntimeError("No /arm_state. Is the robot driver (Terminal 1) running?")
        self.spin(0.5)                         # newest reading after the arm is still
        return self.state[:5].copy()


def touch_errors(hardware, points, signs, offsets):
    q = np.radians(np.asarray(hardware) * signs + offsets)
    return np.array([np.linalg.norm(fingertip_position(h) - p) * 1000
                     for h, p in zip(q, np.asarray(points))])


def fit(hardware, points, signs, start):
    """Offsets (deg) for pan, lift, elbow and wrist flex, starting from the current
    ones. Wrist roll is kept: it barely moves the fingertip, so the touches cannot
    pin it down and a free fit trades it against the pan."""
    hw, pts = np.radians(np.asarray(hardware)), np.asarray(points)
    start = np.asarray(start, dtype=float)

    def full(d4):
        return np.radians(np.append(d4, start[4]))

    def residual(d4):
        return np.concatenate([fingertip_position(h * signs + full(d4)) - p
                               for h, p in zip(hw, pts)])

    r = least_squares(residual, start[:4])
    return np.append(r.x, start[4])


def leave_one_out(hardware, points, signs, start):
    errs = []
    for i in range(len(points)):
        h = [x for k, x in enumerate(hardware) if k != i]
        p = [x for k, x in enumerate(points) if k != i]
        off = fit(h, p, signs, start)
        errs.append(touch_errors([hardware[i]], [points[i]], signs, off)[0])
    return np.array(errs)


def write_copy(offsets, limits):
    cfg = yaml.safe_load(HW_YAML.read_text())
    cfg["joints"]["offsets_deg"] = [round(float(o), 1) for o in offsets]
    cfg["joints"]["limits_deg"] = [[float(a), float(b)] for a, b in limits]
    OUT_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {OUT_YAML}  (config/hardware_parameters.yaml NOT changed)")


def main():
    cfg = yaml.safe_load(HW_YAML.read_text())["joints"]
    signs = np.array(cfg["signs"], dtype=float)
    current = np.array(cfg["offsets_deg"], dtype=float)

    rec = Recorder()
    hardware, points = load_touches()
    if points:
        print(f"Loaded {len(points)} earlier touches from {TOUCH_FILE.name}.")
    print("Motors must be OFF (./run_delilah.sh --no-speech). Spread the touches: near/far, "
          "left/right, and hold the gripper the way it grasps (pointing steeply down) for most.\n"
          "Enter = add a touch, 'fit' (8+ touches), 'undo', 'list', 'q'.\n")
    try:
        while True:
            cmd = input(f"[{len(points)} touches] Lay the tag flat, hands and arm away from it, "
                        "then Enter (or fit/undo/list/q): ").strip().lower()
            if cmd == "q":
                return
            if cmd == "undo":
                if points:
                    hardware.pop(); points.pop(); save_touches(hardware, points)
                    print("  removed the last touch")
                continue
            if cmd == "list":
                errs = touch_errors(hardware, points, signs, current) if points else []
                for i, (p, e) in enumerate(zip(points, errs), 1):
                    print(f"  {i}: tag x={p[0]*100:.1f} y={p[1]*100:+.1f} cm, "
                          f"error with current offsets {e:.0f} mm")
                continue
            if cmd == "fit":
                if len(points) < 5:
                    print("  Need at least 5 touches (8+ recommended)."); continue
                before = touch_errors(hardware, points, signs, current)
                new = fit(hardware, points, signs, current)
                after = touch_errors(hardware, points, signs, new)
                loo = leave_one_out(hardware, points, signs, current)
                print("\n  joint          current   new     change")
                for n, c, o in zip(NAMES, current, new):
                    print(f"  {n:13s} {c:7.1f} {o:7.1f}  {o - c:+6.1f} deg")
                print(f"  touch errors, current offsets: mean {before.mean():.0f} mm, worst {before.max():.0f} mm")
                print(f"  touch errors, new offsets:     mean {after.mean():.0f} mm, worst {after.max():.0f} mm")
                print(f"  predicting a touch it has not seen (leave-one-out): mean {loo.mean():.0f} mm, "
                      f"worst {loo.max():.0f} mm  <- the honest accuracy")
                for i, (b, a) in enumerate(zip(before, after), 1):
                    print(f"    touch {i}: {b:4.0f} -> {a:4.0f} mm")
                if input("  Write these offsets to hardware_parameters_aruco.yaml (a copy)? [y/N] "
                         ).strip().lower() == "y":
                    write_copy(new, hardware_limits(signs, new))
                continue

            tag, spread = rec.measure_tag()
            if tag is None:
                print("  The camera did not find the tag. Is it flat, lit and fully in view?")
                continue
            print(f"  tag centre: x={tag[0]*100:.1f} cm  y={tag[1]*100:+.1f} cm  "
                  f"(spread {np.round(spread, 1)} mm)")
            input("  Now touch the tip of the FIXED jaw to the centre of the tag, hold still, Enter: ")
            q = rec.joints()
            hardware.append(list(q))
            points.append(list(tag))
            save_touches(hardware, points)
            e = touch_errors([q], [tag], signs, current)[0]
            print(f"  recorded joints {np.round(q, 1)}  (current offsets miss this touch by {e:.0f} mm)")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        rec.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
