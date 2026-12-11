"""Grasp the Reese's cup using the ArUco tag's centre as its position.

Same digital-twin plan and real-arm execution as the normal fetch, but the
target position comes from the ArUco tag (the cup sits centred on the tag)
instead of the YOLO bounding box. If this grasp works and the normal fetch
does not, the error is in how vision locates the cup, not in the arm.
Nothing in the existing files changes.

Run with the system up and motors on (Terminal 1):
    ./run_delilah.sh --probe --no-speech        (do NOT trigger a fetch meanwhile)
Then (new terminal):
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    cd /home/team5/delilah-final/Don-t-Lie-to-Delilah-CIndy
    ~/miniconda3/envs/vision/bin/python aruco_grasp.py --dry-run    # plan only, no motion
    ~/miniconda3/envs/vision/bin/python aruco_grasp.py --probe      # stop at grasp pose, jaws open
    ~/miniconda3/envs/vision/bin/python aruco_grasp.py              # full grasp into the tray
"""

import argparse
import time
from pathlib import Path

import numpy as np
import rclpy

from aruco_reach import ArucoReach, EF
from digital_twin import DigitalTwin, load_fetch_config
from hardware_executor import FetchAborted, GraspMissed, HardwareExecutor, to_model
from kinematics.forward_kinematics import JOINT_LIMITS, grasp_position, within_joint_limits

TABLE_Z = -0.03495
FULL_WITHIN_M = 0.06      # full correction while the gripper is this close to the cup
NONE_BEYOND_M = 0.15      # no correction this far away (start, tray, home untouched)


def shift_point(q, delta, iterations=4):
    """Joint angles (rad) moving the grasp point by `delta` (m), smallest joint change."""
    target = grasp_position(q) + delta
    q = q.copy()
    lower, upper = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
    locked = np.zeros(5, dtype=bool)
    for _ in range(iterations * 3):
        error = target - grasp_position(q)
        if np.linalg.norm(error) < 1e-4:
            break
        J = np.zeros((3, 5))
        for j in range(5):
            if locked[j]:
                continue          # joint at its limit: the others make the move
            dq = np.zeros(5)
            dq[j] = 1e-5
            J[:, j] = (grasp_position(q + dq) - grasp_position(q)) / 1e-5
        step = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), error)
        q_next = q + step
        hit = (q_next < lower) | (q_next > upper)
        locked |= hit
        q = np.clip(q_next, lower, upper)
    return q


def shift_plan(plan, cup_xy, right_m, down_m):
    """Move the gripper path right/down near the cup, fading out away from it.

    right = towards the robot's right (-y), down = -z, both in the arm-base frame."""
    delta = np.array([0.0, -right_m, -down_m])
    cup = np.array([cup_xy[0], cup_xy[1], TABLE_Z + 0.0085])
    out = plan.commands.copy()
    for i, row in enumerate(plan.commands):
        q = np.radians(row[:5])
        dist = np.linalg.norm(grasp_position(q) - cup)
        w = np.clip((NONE_BEYOND_M - dist) / (NONE_BEYOND_M - FULL_WITHIN_M), 0.0, 1.0)
        if w <= 0:
            continue
        w = w * w * (3 - 2 * w)             # smooth ramp, no jerk at the edges
        q_new = shift_point(q, w * delta)
        if not within_joint_limits(q_new) or np.linalg.norm(grasp_position(q_new) - grasp_position(q) - w * delta) > 0.002:
            raise RuntimeError("the arm cannot reach the corrected position within its joint limits; use a smaller "
                               "correction or move the cup")
        out[i, :5] = np.degrees(q_new)
    plan.commands = out
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true",
                    help="stop at the grasp pose with the jaws open (20 s), then back out")
    ap.add_argument("--dry-run", action="store_true", help="locate and plan only, never move")
    ap.add_argument("--view", action="store_true", help="show the plan in the MuJoCo viewer")
    ap.add_argument("--right-cm", type=float, default=0.0,
                    help="move the gripper this much to the robot's RIGHT at the cup (negative = left)")
    ap.add_argument("--down-cm", type=float, default=0.0,
                    help="move the gripper this much LOWER at the cup (negative = higher)")
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--calib", default=f"{EF}/config/calib.yaml")
    args = ap.parse_args()

    config = load_fetch_config()
    twin = DigitalTwin(config)

    rclpy.init()
    node = ArucoReach(args.calib, args.marker_id)
    ex = HardwareExecutor(node, config)
    try:
        node.wait_for_arm()
        print("Looking for the tag...")
        tag, spread = node.locate_tag()
        if tag is None:
            input("Tag not visible (the cup is probably covering it). Lift the cup off, "
                  "hands away, then Enter: ")
            tag, spread = node.locate_tag()
            if tag is None:
                print("Still no tag. Check lighting and that the whole tag is in view.")
                return
            print(f"Tag centre: x={tag[0]*100:.1f} cm  y={tag[1]*100:+.1f} cm")
            input("Put the Reese's cup back, CENTRED on the tag, hands away, then Enter: ")
        else:
            print(f"Tag centre: x={tag[0]*100:.1f} cm  y={tag[1]*100:+.1f} cm "
                  f"(frame spread {np.round(spread, 1)} mm)")
            print("Make sure the Reese's cup is centred on the tag.")

        try:
            arm = to_model(node, node.feedback())
        except RuntimeError:
            print("No /arm_state: is the robot driver (Terminal 1) running?")
            return

        print("Planning in the digital twin (1-3 minutes)...", flush=True)
        started = time.monotonic()
        plan = twin.plan("reeses", tag[:2], None, {}, real_arm=arm, view=args.view)
        print(f"Twin: {plan.message} ({time.monotonic() - started:.0f} s)")
        if not plan.success:
            print("No safe plan. Move the tag + cup about 3 cm (further from the robot) and retry.")
            return
        if args.right_cm or args.down_cm:
            shift_plan(plan, tag[:2], args.right_cm / 100, args.down_cm / 100)
            print(f"Correction applied near the cup: {args.right_cm:+.1f} cm right, "
                  f"{args.down_cm:+.1f} cm down")
            for row in plan.commands:       # hardware limits, before anything moves
                node.validate(np.radians(row[:5]))
        if args.dry_run:
            print("Dry run: arm not moved.")
            return

        node.wait(0.3)                     # fresh /arm_state after planning
        log = Path(__file__).resolve().parent / "logs" / time.strftime("%Y%m%d_%H%M%S_aruco_reeses.csv")
        result = ex.execute(plan, probe=args.probe, log_path=log)
        print(f"RESULT: {result}")

    except GraspMissed as error:
        print(f"RESULT: grasp missed ({error})")
    except (FetchAborted, RuntimeError) as error:
        print(f"RESULT: stopped ({error})")
        node.hold()
    except KeyboardInterrupt:
        print("\nStopped.")
        node.hold()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
