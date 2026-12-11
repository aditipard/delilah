"""Delilah fetch coordinator: emotion -> object -> vision -> digital twin -> real arm.

    /target_object (String, from Delilah_Multimodal)   e.g. "tissues"
        -> /target_item (String, to emotion_fetch vision_node)
        <- /item_pose  (PoseStamped, arm_base frame)  + /scene_items (String JSON)
        -> digital twin (MuJoCo simulation) plans and verifies the pick-and-place
        -> /arm_commands (to lekiwi_ros robot_node), feedback from /arm_state
    /fetch_status (String): "busy:<obj>", "done:<obj>", "failed:<obj>:<reason>", "planned:<obj>"

Run (system ROS 2 sourced, `vision` conda env):
    python delilah_fetch_node.py              # plan only, real arm does not move
    python delilah_fetch_node.py --execute    # move the real arm
    python delilah_fetch_node.py --view       # show each plan in the MuJoCo viewer
Test without speech:
    ros2 topic pub --once /target_object std_msgs/String "{data: tissues}"
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from digital_twin import DigitalTwin, load_fetch_config
from hardware_executor import HardwareExecutor, FetchAborted, GraspMissed, to_model
from robot_control import RobotControl, CONFIG as HW_CONFIG


class DelilahFetch(RobotControl):

    def __init__(self, execute, view, probe=False):
        super().__init__(node_name="delilah_fetch")
        self.config = load_fetch_config()
        self.twin = DigitalTwin(self.config)
        self.arm = HardwareExecutor(self, self.config)
        self.execute_motion = execute
        self.probe = probe
        self.view = view

        self.request = None
        self.busy = False
        self.poses = []
        self.scene = {}
        self.scene_hist = {}
        self.locating = None
        self.widths = []

        topic = HW_CONFIG["ros"]["target_object_topic"]
        self.create_subscription(String, topic, self.on_target, 10)
        self.create_subscription(PoseStamped, "/item_pose", self.on_pose, 10)
        self.create_subscription(String, "/scene_items", self.on_scene, 10)
        self.vision_pub = self.create_publisher(String, "/target_item", 10)
        self.status_pub = self.create_publisher(String, "/fetch_status", 10)

        mode = ("PROBE (arm stops at the grasp pose, no grasp)" if execute and probe
                else "EXECUTE (real arm moves)" if execute else "PLAN ONLY (real arm stays still)")
        self.get_logger().info(f"Delilah fetch ready. Mode: {mode}. Waiting on {topic}")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def on_target(self, msg):
        name = self.twin.canonical(msg.data)
        if not name:
            return
        if self.busy:
            self.get_logger().warn(f"Busy, ignoring request for {name}")
            return
        if name not in self.twin.objects:
            self.get_logger().warn(f"Unknown object: {msg.data}")
            return
        self.request = name

    def on_pose(self, msg):
        if msg.header.frame_id != self.config["vision"]["expected_frame_id"]:
            self.get_logger().warn(f"Ignoring /item_pose in frame {msg.header.frame_id}")
            return
        q = msg.pose.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)
        self.poses.append((msg.pose.position.x, msg.pose.position.y, yaw))

    def on_scene(self, msg):
        try:
            self.scene = json.loads(msg.data)
        except ValueError:
            return
        if self.locating is not None:
            for item, row in self.scene.items():
                self.scene_hist.setdefault(item, []).append(row)
        seen = self.scene.get(self.locating)
        if seen is not None and len(seen) > 3 and seen[3] > 0:
            self.widths.append(seen[3])

    def neighbours(self, target, min_frames=2):
        """Every item vision saw during the locate window, not only in its last
        frame (a neighbour YOLO missed in that one frame used to vanish from
        the plan): median position and width, best confidence. Items seen in
        fewer than min_frames frames are taken for flicker and left out."""
        scene = {}
        for item, rows in self.scene_hist.items():
            if item == target or len(rows) < min_frames:
                continue
            rows = np.asarray(rows, dtype=float)
            widths = rows[:, 3][rows[:, 3] > 0] if rows.shape[1] > 3 else []
            scene[item] = [float(np.median(rows[:, 0])), float(np.median(rows[:, 1])),
                           float(rows[:, 2].max()),
                           float(np.median(widths)) if len(widths) else -1.0]
        return scene

    def status(self, text):
        self.status_pub.publish(String(data=text))
        self.get_logger().info(f"STATUS {text}")

    # ------------------------------------------------------------------
    # Fetch pipeline
    # ------------------------------------------------------------------

    def locate(self, name):
        """Ask vision for the object; median of a few stable poses."""
        cfg = self.config["vision"]
        self.poses, self.scene, self.widths, self.scene_hist = [], {}, [], {}
        self.locating = name
        self.vision_pub.publish(String(data=name))
        end = time.monotonic() + cfg["locate_timeout_s"]
        try:
            while time.monotonic() < end and len(self.poses) < cfg["poses_to_average"]:
                rclpy.spin_once(self, timeout_sec=0.1)
        finally:
            self.vision_pub.publish(String(data=""))      # vision node goes idle
            self.locating = None

        if not self.poses:
            return None, None
        poses = np.asarray(self.poses)
        x, y = np.median(poses[:, 0]), np.median(poses[:, 1])
        yaw = float(np.median(poses[:, 2]))
        return np.array([x, y]), yaw

    def real_arm(self):
        """Real arm pose in the simulation's convention (signs/offsets applied)."""
        try:
            return to_model(self, self.feedback())
        except RuntimeError:
            return None

    def learn_real(self, plan, outcome):
        """Teach the plan memory what happened on the real arm."""
        if plan is None or not plan.success or plan.grasp is None:
            return
        try:
            self.twin.memory.record(plan.target, self.twin.objects[plan.target]["dimensions"],
                                    plan.center, plan.yaw, plan.grasp, plan.delivery, outcome,
                                    note="real arm")
            self.get_logger().info(f"Plan memory updated: {outcome}")
        except Exception as error:      # learning must never stop the robot pipeline
            self.get_logger().warn(f"Could not update the plan memory: {error}")

    def fetch(self, name):
        self.busy = True
        self.status(f"busy:{name}")
        plan = None
        try:
            xy, yaw = self.locate(name)
            if xy is None:
                self.status(f"failed:{name}:not_seen")
                return
            self.get_logger().info(f"{name} seen at x={xy[0]:.3f} y={xy[1]:.3f} m")

            arm = self.real_arm()
            if arm is None:
                if self.execute_motion:
                    self.status(f"failed:{name}:no_arm_state")
                    return
                self.get_logger().warn("No /arm_state; planning from the simulation home pose")

            scene = self.neighbours(name)
            started = time.monotonic()
            width = float(np.median(self.widths)) if self.widths else None
            plan = self.twin.plan(name, xy, yaw, scene, real_arm=arm, view=self.view,
                                  target_width=width)
            self.get_logger().info(
                f"Twin: {plan.message} ({time.monotonic() - started:.1f} s)")
            if not plan.success:
                self.status(f"failed:{name}:too_far" if "too far" in plan.message
                            else f"failed:{name}:too_close" if "too close" in plan.message
                            else f"failed:{name}:no_safe_plan")
                return

            if not self.execute_motion:
                self.status(f"planned:{name}")
                return

            self.wait(0.3)                    # fresh /arm_state after planning
            log = Path(__file__).resolve().parent / "logs" / time.strftime(f"%Y%m%d_%H%M%S_{name}.csv")
            result = self.arm.execute(plan, probe=self.probe, log_path=log)
            if result == "done":
                self.learn_real(plan, "real_done")
            self.status(f"{result}:{name}")

        except GraspMissed as error:
            self.get_logger().error(str(error))
            self.learn_real(plan, "real_grasp_missed")
            self.status(f"failed:{name}:grasp_missed")
        except (FetchAborted, RuntimeError) as error:
            self.get_logger().error(f"Fetch stopped: {error}")
            # A collision/stall during the motion counts against this grasp; lost
            # feedback, disabled motion or a moved arm are not the grasp's fault.
            if isinstance(error, FetchAborted) and "since planning" not in str(error):
                self.learn_real(plan, "real_failed")
            self.status(f"failed:{name}:{error}")
        finally:
            self.request = None
            self.busy = False

    def run(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.request is not None:
                self.fetch(self.request)
                # Requests that arrived while busy were dropped in on_target.


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true",
                        help="move the real arm (also needs allow_motion and "
                             "mapping_verified in config/hardware_parameters.yaml)")
    parser.add_argument("--probe", action="store_true",
                        help="with --execute: stop at the grasp pose with the jaws open, "
                             "report the position error, then back out (no grasp)")
    parser.add_argument("--view", action="store_true",
                        help="show each twin plan in the MuJoCo viewer")
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = DelilahFetch(execute=args.execute, view=args.view, probe=args.probe)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if args.execute:
            node.hold()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
