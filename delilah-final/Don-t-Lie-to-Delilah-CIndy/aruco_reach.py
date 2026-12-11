"""Point the gripper's FIXED-jaw fingertip at the centre of the ArUco tag.

A direct accuracy test of the whole chain (camera calibration -> arm joint
offsets -> kinematics): the camera finds the tag lying flat on the table, the
arm puts its fixed-jaw fingertip a little above the tag's centre and holds
still. Whatever gap you see between the fingertip and the tag centre is the
real error the fetch has to live with. Nothing in the existing files changes.

Steps the arm makes (each one waits for Enter):
  ready pose -> 5 cm above the tag -> hover height above the tag (hold, measure)
  -> back up to 5 cm above -> ready pose.

Run with the system up and motors on (Terminal 1):
    ./run_delilah.sh --probe --no-speech        (do NOT trigger a fetch meanwhile)
Then (new terminal):
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    cd /home/team5/delilah-final/Don-t-Lie-to-Delilah-CIndy
    ~/miniconda3/envs/vision/bin/python aruco_reach.py --dry-run     # plan only, no motion
    ~/miniconda3/envs/vision/bin/python aruco_reach.py               # moves the arm
Options: --hover-cm 2.0 (fingertip height above the tag), --marker-id 0.
"""

import argparse
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

from digital_twin import DigitalTwin, load_fetch_config
from hardware_executor import HardwareExecutor
from kinematics.forward_kinematics import (
    JOINT_LIMITS, fingertip_position, joint_positions, within_joint_limits)
from kinematics.inverse_kinematics import inverse_kinematics
from robot_control import RobotControl

EF = "/home/team5/backups for Movement Delihkajsa/Delilah_Project/emotion_fetch"
sys.path.insert(0, EF)
from emotion_fetch.projection import load_calib, pixel_to_base  # noqa: E402


class ArucoReach(RobotControl):

    def __init__(self, calib, marker_id):
        super().__init__(node_name="aruco_reach")
        self.K, self.dist, self.T_bc, self.table_z = load_calib(calib)
        self.marker_id = marker_id
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters())
        self.bridge = CvBridge()
        self.points = None
        self.create_subscription(Image, "/image_raw", self.on_image, 1)

    def on_image(self, msg):
        if self.points is None:
            return
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is None or self.marker_id not in ids.flatten():
            return
        c = corners[list(ids.flatten()).index(self.marker_id)].reshape(4, 2).astype(float)
        p0, p1, p2, p3 = c
        d1, d2 = p2 - p0, p3 - p1          # true centre = where the diagonals cross
        s = np.cross(p1 - p0, d2) / np.cross(d1, d2)
        u, v = p0 + s * d1
        p = pixel_to_base(u, v, self.K, self.dist, self.T_bc, self.table_z)
        if p is not None:
            self.points.append(p)

    def wait_for_arm(self, timeout=10.0):
        """ROS discovery can take a few seconds: wait for the first /arm_state."""
        end = time.monotonic() + timeout
        while self.state is None and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.state is None:
            raise RuntimeError("No /arm_state after 10 s. Is the robot driver (Terminal 1) running?")

    def locate_tag(self, frames=15, timeout=10.0):
        self.points = []
        end = time.monotonic() + timeout
        while time.monotonic() < end and len(self.points) < frames:
            rclpy.spin_once(self, timeout_sec=0.1)
        pts, self.points = np.array(self.points), None
        if len(pts) < 3:
            return None, None
        return np.median(pts, axis=0), np.std(pts[:, :2], axis=0) * 1000


def solve_fingertip(point, q_start, table_z):
    """Joint angles (rad) putting the fixed-jaw fingertip at `point`, pointing down-ish."""
    yaw = np.arctan2(point[1], point[0])
    best = None
    for pitch_deg in (-90, -80, -70, -60, -50, -40):
        pitch = np.radians(pitch_deg)
        direction = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        r = inverse_kinematics(point, q_initial=q_start, direction=direction,
                               tool="fingertip", attempts=6, max_iterations=300)
        if not r["success"] or not within_joint_limits(r["q"]):
            continue
        q = r["q"]
        # every joint of the arm stays at least 1 cm above the table
        if np.min(np.asarray(joint_positions(q))[:, 2]) < table_z + 0.01:
            continue
        err = np.linalg.norm(fingertip_position(q) - point)
        cost = err * 1000 + 0.2 * np.degrees(np.max(np.abs(q - q_start)))
        if best is None or cost < best[0]:
            best = (cost, q, pitch_deg, err)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hover-cm", type=float, default=2.0, help="fingertip height above the tag")
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--calib", default=f"{EF}/config/calib.yaml")
    ap.add_argument("--dry-run", action="store_true", help="locate and plan only, never move")
    args = ap.parse_args()

    config = load_fetch_config()
    twin = DigitalTwin(config)          # narrows joint limits to the calibrated, safe ranges
    ready_deg = np.asarray(config["twin"]["ready_pose_deg"], dtype=float)

    rclpy.init()
    node = ArucoReach(args.calib, args.marker_id)
    ex = HardwareExecutor(node, config)
    moved = False
    try:
        node.wait_for_arm()
        start = ex.state()                         # model degrees + gripper %
        print(f"Arm now (model deg): {np.round(start[:5], 1)}  gripper {start[5]:.0f} %")

        print("Looking for the tag (keep it flat on the table, nothing covering it)...")
        tag, spread = node.locate_tag()
        if tag is None:
            print("Tag not found. Check lighting / that the whole tag is in view.")
            return
        print(f"Tag centre (arm base): x={tag[0]*100:.1f} cm  y={tag[1]*100:+.1f} cm  "
              f"(frame spread {np.round(spread, 1)} mm)")

        hover = tag + np.array([0, 0, args.hover_cm / 100])
        above = tag + np.array([0, 0, args.hover_cm / 100 + 0.05])
        q_ready = np.radians(ready_deg)
        plan_hover = solve_fingertip(hover, q_ready, node.table_z)
        if plan_hover is None:
            print("No safe arm pose reaches the tag there. Move the tag ~3 cm and retry.")
            return
        plan_above = solve_fingertip(above, plan_hover[1], node.table_z)
        if plan_above is None:
            print("No safe arm pose 5 cm above the tag. Move the tag and retry.")
            return

        grip = start[5]
        ready6 = np.append(ready_deg, grip)
        hover6 = np.append(np.degrees(plan_hover[1]), grip)
        above6 = np.append(np.degrees(plan_above[1]), grip)
        print(f"Plan: fingertip pitch {plan_hover[2]} deg, model error {plan_hover[3]*1000:.1f} mm")
        print(f"  above joints {np.round(above6[:5], 1)}")
        print(f"  hover joints {np.round(hover6[:5], 1)}")
        for q in (ready6, above6, hover6):
            node.validate(np.radians(q[:5]))       # hardware limits, raises if unsafe

        if args.dry_run:
            print("Dry run: arm not moved.")
            return

        node.check_permission()
        ex.last_command, ex.correction, ex.log, ex.grip_floor = start, np.zeros(5), [], None

        input("\nHands clear. Enter = move to the ready pose: ")
        moved = True
        ex.move_direct(ready6)
        input("Enter = move 5 cm above the tag: ")
        ex.move_direct(above6)
        input(f"Enter = lower the fixed-jaw fingertip to {args.hover_cm:.1f} cm above the tag: ")
        ex.move_direct(hover6)

        meas = ex.state()
        tip = fingertip_position(np.radians(meas[:5]))
        d = (tip - hover) * 1000
        print(f"\nFrom the joint readings the fingertip is off the target by: forward {d[0]:+.0f} mm, "
              f"left {d[1]:+.0f} mm, up {d[2]:+.0f} mm")
        print("NOW MEASURE: from the tag's centre to the point straight under the fixed-jaw tip.")
        print("  forward (+ = fingertip further from the robot than the tag centre) ... mm")
        print("  left    (+ = fingertip to the robot's LEFT of the tag centre)     ... mm")
        print(f"  height  (fingertip above the tag; should be {args.hover_cm*10:.0f} mm)  ... mm")
        input("Enter = go back up: ")
        ex.move_direct(above6)
        input("Enter = back to the ready pose: ")
        ex.move_direct(ready6)
        print("Done. The arm stays at the ready pose. Support it before stopping the driver "
              "(Ctrl+C in Terminal 1 makes it go limp).")

    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except RuntimeError as error:
        print(f"\nStopped: {error}")
    finally:
        if moved:
            node.hold()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
