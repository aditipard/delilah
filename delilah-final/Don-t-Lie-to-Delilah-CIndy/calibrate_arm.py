"""Calibrate the real arm's joint offsets against the camera (motors OFF).

Why: the kinematic model / simulation and the robot's LeRobot calibration
disagree about where each joint's zero is. Sending the simulation's angles
unchanged puts the real gripper somewhere else. This tool measures that
difference so that the arm goes where the camera sees an item.

How: you put the Reese's cup on the table, the camera measures it (same vision
pipeline the fetch uses), you touch the tip of the gripper's FIXED jaw to the
centre of the cup's top, and the tool records the joint angles. From 6+ touches
it fits a sign and an offset per joint (model = hardware * sign + offset) so the
model fingertip lands on the measured points, then writes them to
config/hardware_parameters.yaml (a backup is kept).

Run with the system in plan mode (robot driver read-only, camera, vision node):
    ../"backups for Movement Delihkajsa/Delilah_Project"/run_delilah.sh --no-speech   (other terminal)
    python calibrate_arm.py            # vision conda env, ROS sourced
Tips: spread the cup over the reachable area (near/far, left/right) and touch
it with different wrist angles (steep and shallow). The fit prints the error
of every touch; anything under ~10 mm is good.
"""

import itertools
import shutil
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from scipy.optimize import least_squares
from std_msgs.msg import Float64MultiArray, String

from kinematics.forward_kinematics import fingertip_position, JOINT_LIMITS

ROOT = Path(__file__).resolve().parent
HW_YAML = ROOT / "config" / "hardware_parameters.yaml"
CALIB_JSON = Path.home() / ".cache/huggingface/lerobot/calibration/robots/lekiwi"
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ITEM = "reeses"
TABLE_Z = -0.03495
TOUCH_FILE = ROOT / "logs" / "calibration_touches_20261208.json"   # loaded at start, saved after every touch


def load_touches():
    import json
    if not TOUCH_FILE.exists():
        return [], []
    d = json.loads(TOUCH_FILE.read_text())
    return [list(h) for h in d["hardware"]], [list(p) for p in d["points"]]


def save_touches(hardware, points):
    import json
    if TOUCH_FILE.exists():
        shutil.copy(TOUCH_FILE, TOUCH_FILE.with_suffix(".json.bak"))
    TOUCH_FILE.write_text(json.dumps({
        "note": "calibrate_arm.py: hardware joint degrees and camera-measured Reese's "
                "top centre (arm_base frame, m)",
        "hardware": [[round(float(v), 2) for v in h] for h in hardware],
        "points": [[round(float(v), 4) for v in p] for p in points]}, indent=1))


class Recorder:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("arm_calibration")
        self.state, self.poses = None, []
        self.node.create_subscription(Float64MultiArray, "/arm_state", self.on_state, 10)
        self.node.create_subscription(PoseStamped, "/item_pose", self.on_pose, 10)
        self.target_pub = self.node.create_publisher(String, "/target_item", 10)

    def on_state(self, msg):
        if len(msg.data) == 6:
            self.state = np.array(msg.data, dtype=float)

    def on_pose(self, msg):
        p = msg.pose.position
        self.poses.append([p.x, p.y, p.z])

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def measure_item(self, needed=5, timeout=12.0):
        self.poses = []
        self.target_pub.publish(String(data=ITEM))
        end = time.monotonic() + timeout
        while time.monotonic() < end and len(self.poses) < needed:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.target_pub.publish(String(data=""))
        if not self.poses:
            return None
        return np.median(np.array(self.poses), axis=0)

    def joints(self):
        self.state = None
        self.spin(0.5)
        if self.state is None:
            raise RuntimeError("No /arm_state. Is the robot driver running?")
        return self.state[:5].copy()


def fit(hardware_deg, points):
    """Best sign/offset per joint. Returns (signs, offsets_deg, errors_mm)."""
    hw = np.radians(np.asarray(hardware_deg))
    pts = np.asarray(points)

    def residual(offsets, signs):
        return np.concatenate([
            fingertip_position(h * signs + offsets) - p for h, p in zip(hw, pts)
        ])

    # Starting guesses: no offset, and multiples of 90 deg on the bending joints.
    guesses = [np.radians(g) for g in itertools.product(
        [0], [-90, 0, 90], [-90, 0, 90], [-90, 0, 90], [0])]

    def search(sign_sets):
        best = None
        for signs in sign_sets:
            signs = np.array(signs, dtype=float)
            for g in guesses:
                r = least_squares(residual, g, args=(signs,), bounds=(-np.pi, np.pi))
                if best is None or r.cost < best[0]:
                    best = (r.cost, signs, r.x)
        return best

    # Joint directions as in the simulation first; search the others only if
    # that cannot explain the touches (wrist roll barely moves the fingertip,
    # so its direction is kept).
    best = search([(1, 1, 1, 1, 1)])
    rms_mm = np.sqrt(2 * best[0] / len(pts)) * 1000
    if rms_mm > 10:
        print(f"  (directions as in the simulation leave {rms_mm:.0f} mm; trying others)")
        best = search([(*s, 1) for s in itertools.product([1, -1], repeat=4)])
    _, signs, offsets = best
    errors = np.linalg.norm(residual(offsets, signs).reshape(-1, 3), axis=1) * 1000
    return signs, np.degrees(offsets), errors


def servo_limits_deg():
    """Calibrated servo ranges (hardware degrees) from the LeRobot calibration file."""
    import json
    files = sorted(CALIB_JSON.glob("usb-*.json"))
    if not files:
        return None
    c = json.loads(files[0].read_text())
    out = []
    for n in NAMES:
        d = c[f"arm_{n}"]
        half = (d["range_max"] - d["range_min"]) / 2 * 360 / 4096
        out.append([-half, half])
    return np.array(out)


def hardware_limits(signs, offsets):
    """Model joint limits expressed in hardware degrees, inside the servo range."""
    model = np.degrees(JOINT_LIMITS)
    hw = (model - offsets[:, None]) / signs[:, None]
    hw = np.sort(hw, axis=1)
    servo = servo_limits_deg()
    if servo is not None:
        hw[:, 0] = np.maximum(hw[:, 0], servo[:, 0])
        hw[:, 1] = np.minimum(hw[:, 1], servo[:, 1])
    return np.round(hw, 1)


def write_config(signs, offsets, limits):
    backup = HW_YAML.with_suffix(f".yaml.bak_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy(HW_YAML, backup)
    text = HW_YAML.read_text()
    cfg = yaml.safe_load(text)
    cfg["joints"]["signs"] = [int(s) for s in signs]
    cfg["joints"]["offsets_deg"] = [round(float(o), 1) for o in offsets]
    cfg["joints"]["limits_deg"] = [[float(a), float(b)] for a, b in limits]
    cfg["joints"]["mapping_verified"] = False   # confirm with a --probe run first
    HW_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {HW_YAML} (backup: {backup.name})")


def main():
    rec = Recorder()
    hardware, points = load_touches()
    if points:
        print(f"Loaded {len(points)} earlier touches from {TOUCH_FILE.name}; new ones are added "
              "and saved after every touch.")
    print(__doc__.split("How:")[0])
    print("Motors must be OFF (plan mode). Press Enter without typing to add a touch; "
          "type 'fit' when you have 6 or more, 'undo' to drop the last, 'q' to quit.\n")
    try:
        while True:
            cmd = input(f"[{len(points)} touches] Place the Reese's cup, hands away, "
                        "then Enter (or fit/undo/q): ").strip().lower()
            if cmd == "q":
                return
            if cmd == "undo" and points:
                hardware.pop(); points.pop(); save_touches(hardware, points); continue
            if cmd == "fit":
                if len(points) < 4:
                    print("Need at least 4 touches (6+ recommended)."); continue
                signs, offsets, errors = fit(hardware, points)
                print("\nFit (model = hardware * sign + offset):")
                for n, s, o in zip(NAMES, signs, offsets):
                    print(f"  {n:13s} sign {int(s):+d}  offset {o:7.1f} deg")
                for i, e in enumerate(errors, 1):
                    print(f"  touch {i}: {e:5.1f} mm")
                print(f"  mean error {errors.mean():.1f} mm, worst {errors.max():.1f} mm")
                limits = hardware_limits(signs, offsets)
                print("  hardware limits:", limits.tolist())
                if input("Write to hardware_parameters.yaml? [y/N] ").strip().lower() == "y":
                    write_config(signs, offsets, limits)
                    print("Next: run_delilah.sh --probe to check, then set mapping_verified: true.")
                continue

            item = rec.measure_item()
            if item is None:
                print("  The camera did not find the Reese's cup. Is it visible?"); continue
            print(f"  cup top centre: x={item[0]:.3f} y={item[1]:.3f} z={item[2]:.3f} m")
            input("  Now touch the tip of the gripper's FIXED jaw to the centre of the "
                  "cup's top, hold still, Enter: ")
            q = rec.joints()
            hardware.append(list(q))
            points.append(list(item))
            save_touches(hardware, points)
            print(f"  recorded joints {np.round(q, 1)}")
    finally:
        rec.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
