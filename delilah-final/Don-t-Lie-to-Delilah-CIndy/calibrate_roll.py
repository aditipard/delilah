"""Calibrate the wrist ROLL offset by eye (motors OFF).

Why: the ArUco touches (calibrate_arm_aruco.py) were all made at one wrist
roll (servo 15 deg), and roll barely moves the fingertip, so they cannot
measure the roll offset. The planner therefore only plans wrist roll near
that one value (fetch.yaml calibrated_servo_range_deg.wrist_roll), which
rules out the top-down grasps the dino and the sunflower need.

How: the jaws' closing line is easy to judge by eye. You hold the gripper
pointing straight down and turn the wrist until the jaws line up with the
arm, in one of two ways:

    ACROSS  the jaws close across the arm: looking out from behind the robot,
            the FIXED jaw is on the LEFT, the moving jaw on the RIGHT
    ALONG   the jaws close along the arm: the FIXED jaw is nearer the robot,
            the moving jaw farther out

(the arm = the line of the upper arm and forearm seen from above; a ruler
laid under the jaws helps). For each pose the tool reads the joints and
computes which model roll angle gives exactly that jaw direction; the roll
offset is the difference to the servo reading. Poses of both kinds, 90 deg
apart, also check the roll direction (sign).

Then the other four offsets are refitted from the saved ArUco touches
(logs/aruco_touches.json) with the new roll, because the fixed-jaw tip moves
~2 mm per 10 deg of roll. You are shown before/after errors and asked before
anything is written. Writing updates config/hardware_parameters.yaml (backup
kept), sets roll_calibrated: true (the planner then allows the full roll
range) and sets mapping_verified: false: check with a --probe run, then set
it back to true.

Run with the system in plan mode (motors off, arm limp) in Terminal 1:
    cd /home/team5/delilah-final && ./run_delilah.sh --no-speech
Terminal 2:
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    cd /home/team5/delilah-final/Don-t-Lie-to-Delilah-CIndy
    ~/miniconda3/envs/vision/bin/python calibrate_roll.py
Commands at the prompt: a = record an ACROSS pose, l = record an ALONG pose,
fit, undo, list, q.
"""

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from kinematics.forward_kinematics import grasp_transform, joint_positions

ROOT = Path(__file__).resolve().parent
HW_YAML = ROOT / "config" / "hardware_parameters.yaml"
SAMPLE_FILE = ROOT / "logs" / "roll_samples.json"   # loaded at start, saved after every pose
MAX_TILT_DEG = 20.0      # gripper must point within this of straight down
KINDS = {"a": "across", "l": "along"}


# ----------------------------------------------------------------------
# Geometry (no ROS: also used by the offline self-test)
# ----------------------------------------------------------------------

def arm_direction(q):
    """Unit vector (x, y) of the arm seen from above: shoulder -> wrist."""
    J = np.asarray(joint_positions(q))
    d = J[3, :2] - J[1, :2]
    return d / np.linalg.norm(d)


def wanted_jaw_direction(q, kind):
    """Direction (x, y) the jaw closing axis (fixed -> moving jaw, the grasp
    frame's x axis) must point for this pose kind."""
    r = arm_direction(q)
    if kind == "along":
        return r                              # fixed jaw near the robot, moving jaw out
    return np.array([r[1], -r[0]])            # across: fixed left, moving right (looking out)


def tilt_deg(q):
    """Angle between the gripper's approach axis and straight down."""
    z = grasp_transform(q)[:3, 2]
    return math.degrees(math.acos(float(np.clip(-z[2], -1.0, 1.0))))


def model_roll_for(q_partial, kind):
    """Model wrist roll (deg) that makes the jaws point as `kind` asks, with the
    other four joints as measured. Scan, then refine."""
    q = np.asarray(q_partial, dtype=float).copy()
    want = wanted_jaw_direction(q, kind)

    def mismatch(roll_deg):
        q[4] = math.radians(roll_deg)
        x = grasp_transform(q)[:3, 0][:2]
        n = np.linalg.norm(x)
        if n < 1e-6:
            return math.pi
        x = x / n
        return math.atan2(want[0] * x[1] - want[1] * x[0], float(want @ x))

    grid = np.arange(-180.0, 180.0, 1.0)
    best = min(grid, key=lambda r: abs(mismatch(r)))
    for step in (0.5, 0.1, 0.02):
        best = min((best - step, best, best + step), key=lambda r: abs(mismatch(r)))
    return float(best), math.degrees(abs(mismatch(best)))


def wrap_deg(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def circular_mean_deg(values):
    v = np.radians(values)
    return math.degrees(math.atan2(np.mean(np.sin(v)), np.mean(np.cos(v))))


def estimate(samples, signs, offsets):
    """samples: [{'kind', 'hardware'(5)}]. Returns (sign, offset, residuals) for
    the roll; the roll direction is chosen by which explains the poses better."""
    rows = []
    for s in samples:
        hw = np.asarray(s["hardware"], dtype=float)
        q = np.radians(hw * signs + offsets)
        roll_model, _ = model_roll_for(q, s["kind"])
        rows.append((roll_model, hw[4]))
    results = []
    for sign in (1.0, -1.0):
        each = wrap_deg([m - sign * h for m, h in rows])
        mean = circular_mean_deg(each)
        res = wrap_deg(each - mean)
        results.append((float(np.sqrt(np.mean(res ** 2))), sign, mean, res))
    _, sign, mean, res = min(results, key=lambda r: r[0])
    return sign, float(mean), res


# ----------------------------------------------------------------------
# Refit of the other joints from the ArUco touches, and writing
# ----------------------------------------------------------------------

def refit_with_roll(signs, offsets):
    from calibrate_arm_aruco import fit, leave_one_out, load_touches, touch_errors
    hardware, points = load_touches()
    if len(points) < 5:
        return None
    before = touch_errors(hardware, points, signs, offsets)
    new = fit(hardware, points, signs, offsets)
    after = touch_errors(hardware, points, signs, new)
    loo = leave_one_out(hardware, points, signs, offsets)
    return new, before, after, loo


def write_config(signs, offsets):
    from calibrate_arm import hardware_limits
    backup = HW_YAML.with_suffix(f".yaml.bak_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy(HW_YAML, backup)
    cfg = yaml.safe_load(HW_YAML.read_text())
    cfg["joints"]["signs"] = [int(s) for s in signs]
    cfg["joints"]["offsets_deg"] = [round(float(o), 1) for o in offsets]
    cfg["joints"]["limits_deg"] = [[float(a), float(b)]
                                   for a, b in hardware_limits(np.asarray(signs, float),
                                                               np.asarray(offsets, float))]
    cfg["joints"]["roll_calibrated"] = True
    cfg["joints"]["mapping_verified"] = False   # confirm with a --probe run first
    HW_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {HW_YAML} (backup: {backup.name})")
    print("mapping_verified is now false, so --execute is refused until you check it:\n"
          "  1. ./run_delilah.sh --probe, ask for the tissues or the Reese's: the arm stops\n"
          "     at the grasp with the jaws open. Check the jaws line up with the item.\n"
          "  2. Then set mapping_verified: true in config/hardware_parameters.yaml.")


# ----------------------------------------------------------------------
# Interactive session
# ----------------------------------------------------------------------

def load_samples():
    if not SAMPLE_FILE.exists():
        return []
    return json.loads(SAMPLE_FILE.read_text()).get("samples", [])


def save_samples(samples):
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_FILE.write_text(json.dumps({
        "note": "calibrate_roll.py: hardware joint degrees with the gripper pointing down and "
                "the jaws lined up across/along the arm",
        "samples": samples}, indent=1))


class ArmReader:
    def __init__(self):
        import rclpy
        from std_msgs.msg import Float64MultiArray
        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node("calibrate_roll")
        self.state = None
        self.node.create_subscription(Float64MultiArray, "/arm_state", self.on_state, 10)

    def on_state(self, msg):
        if len(msg.data) == 6:
            self.state = np.asarray(msg.data, dtype=float)

    def joints(self):
        self.state = None
        end = time.monotonic() + 10.0
        while self.state is None and time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.2)
        if self.state is None:
            raise RuntimeError("No /arm_state. Is the robot driver (Terminal 1) running?")
        end = time.monotonic() + 0.5             # newest reading after the arm is still
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        return self.state[:5].copy()

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def describe_fit(samples, signs, offsets):
    kinds = {s["kind"] for s in samples}
    sign, roll, res = estimate(samples, signs, offsets)
    print(f"\n  roll direction (sign): {int(sign):+d}   roll offset: {roll:.1f} deg "
          f"(now {offsets[4]:.1f}, change {wrap_deg(roll - offsets[4]):+.1f})")
    for i, (s, r) in enumerate(zip(samples, res), 1):
        print(f"    pose {i} ({s['kind']:6s}): {r:+5.1f} deg from the mean")
    spread = float(np.sqrt(np.mean(res ** 2)))
    print(f"  spread {spread:.1f} deg  (under ~4 deg is good: about the accuracy of lining up by eye)")
    if kinds != {"across", "along"}:
        print("  NOTE: record both kinds (a and l) to check the roll direction.")
    return sign, roll, spread


def main():
    cfg = yaml.safe_load(HW_YAML.read_text())["joints"]
    signs = np.array(cfg["signs"], dtype=float)
    offsets = np.array(cfg["offsets_deg"], dtype=float)
    samples = load_samples()
    if samples:
        print(f"Loaded {len(samples)} earlier poses from {SAMPLE_FILE.name} ('undo' removes the last).")
    print(__doc__.split("How:")[1].split("Then the other")[0])
    print("Record 3+ ACROSS and 3+ ALONG poses at different places over the table, then 'fit'.\n")

    reader = ArmReader()
    try:
        while True:
            cmd = input(f"[{len(samples)} poses] a = ACROSS pose, l = ALONG pose, "
                        "fit / undo / list / q: ").strip().lower()
            if cmd == "q":
                return
            if cmd == "undo":
                if samples:
                    samples.pop(); save_samples(samples); print("  removed the last pose")
                continue
            if cmd == "list":
                for i, s in enumerate(samples, 1):
                    print(f"  {i}: {s['kind']:6s} servo {np.round(s['hardware'], 1)}")
                continue
            if cmd in KINDS:
                hw = reader.joints()
                q = np.radians(hw * signs + offsets)
                tilt = tilt_deg(q)
                if tilt > MAX_TILT_DEG:
                    print(f"  The gripper is {tilt:.0f} deg from pointing straight down "
                          f"(max {MAX_TILT_DEG:.0f}). Point it more steeply down and retry.")
                    continue
                samples.append({"kind": KINDS[cmd], "hardware": [round(float(v), 2) for v in hw]})
                save_samples(samples)
                roll_model, _ = model_roll_for(q, KINDS[cmd])
                print(f"  recorded {KINDS[cmd]} pose: servo roll {hw[4]:.1f} deg, tilt {tilt:.0f} deg; "
                      f"this pose alone says roll offset {wrap_deg(roll_model - signs[4] * hw[4]):.1f} deg")
                continue
            if cmd == "fit":
                if len(samples) < 4:
                    print("  Need at least 4 poses (3 of each kind recommended)."); continue
                sign, roll, spread = describe_fit(samples, signs, offsets)
                new_signs = signs.copy(); new_signs[4] = sign
                start = offsets.copy(); start[4] = roll
                refit = refit_with_roll(new_signs, start)
                if refit is None:
                    print("  No ArUco touches found to refit the other joints; not writing.")
                    continue
                new, before, after, loo = refit
                print("\n  joint          current    new    change")
                names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
                for n, c, o in zip(names, offsets, new):
                    print(f"  {n:13s} {c:7.1f} {o:7.1f}  {o - c:+6.1f} deg")
                print(f"  ArUco touches with the new roll, before refit: mean {before.mean():.0f} mm; "
                      f"after: mean {after.mean():.0f} mm, worst {after.max():.0f} mm; "
                      f"unseen-touch prediction {loo.mean():.0f} mm")
                if spread > 6:
                    print("  The poses disagree a lot; check them with 'list', 'undo' bad ones, "
                          "and add more before writing.")
                if input("  Write this to config/hardware_parameters.yaml? [y/N] ").strip().lower() == "y":
                    write_config(new_signs, new)
                continue
            print("  Unknown command.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        reader.close()


if __name__ == "__main__":
    main()
