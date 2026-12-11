"""Stream a digital-twin plan to the real LeKiwi arm (robot_node: /arm_commands, /arm_state).

The twin's plan is a dense list of [5 joints deg, gripper %] commands, one per
simulation step. Here it is split into segments (arm moving / gripper moving),
each segment is resampled to the allowed joint speed and streamed at the
robot_node rate, and every segment ends with a settle check:

* arm segments: wait until the joints arrive; a small integral correction
  removes the steady-state sag of the servos under gravity;
* gripper closing: the real jaw stops on the object long before 0 %. The stall
  is detected, the grip is held a little tighter than the stall position, and
  a jaw that closed on nothing aborts the fetch;
* any joint far from its command for too long (collision, stall) -> hold.

Safety gates of RobotControl (allow_motion, mapping_verified, exactly one
robot driver, joint limits) are kept.
"""

import csv
import time
from pathlib import Path

import numpy as np
import rclpy

from kinematics.forward_kinematics import grasp_position

from robot_control import RobotControl, CONFIG as HW_CONFIG


class FetchAborted(RuntimeError):
    pass


class GraspMissed(FetchAborted):
    pass


def to_model(robot, state):
    """Hardware [5 deg, gripper %] -> simulation convention (signs/offsets)."""
    state = np.asarray(state, dtype=float).copy()
    state[:5] = state[:5] * robot.signs + robot.offsets
    return state


def split_segments(commands, eps=1e-6, pause_steps=None, corner_deg=45.0):
    """Split dense commands into runs where only the arm or only the gripper moves.

    pause_steps: if given, an arm run is also split where the simulation held
    still for at least this many steps (its waypoints: above the object, at
    the grasp, above the tray, ...) and where the path turns by more than
    corner_deg in joint space (a joint would reverse at full speed), so every
    move gets its own smooth start and stop."""
    commands = np.asarray(commands, dtype=float)
    segments = []
    current_kind, current = None, [commands[0]]
    still = 0
    last_dir = None
    corner_cos = np.cos(np.radians(corner_deg))

    for prev, nxt in zip(commands[:-1], commands[1:]):
        arm_moves = np.max(np.abs(nxt[:5] - prev[:5])) > eps
        grip_moves = abs(nxt[5] - prev[5]) > eps
        if not arm_moves and not grip_moves:
            still += 1
            continue                                   # sim settle step
        kind = "arm" if arm_moves else "gripper"
        step = nxt[:5] - prev[:5]
        direction = step / max(np.linalg.norm(step), 1e-12) if arm_moves else None
        waypoint = False
        if pause_steps is not None and kind == "arm" and current_kind == "arm":
            corner = (last_dir is not None and len(current) >= 3
                      and float(direction @ last_dir) < corner_cos)
            waypoint = still >= pause_steps or corner
        if current_kind is not None and (kind != current_kind or waypoint):
            segments.append((current_kind, np.asarray(current)))
            current = [prev]
        current_kind = kind
        current.append(nxt)
        still = 0
        last_dir = direction

    if current_kind is not None:
        segments.append((current_kind, np.asarray(current)))
    return segments


def time_profile(points, speed, accel, tick):
    """Samples along an arm path, one per tick, with a trapezoidal speed profile:
    accelerate, cruise, decelerate to a stop at the end.

    speed: deg/s, one value for all joints or one per joint (5). Every joint
    stays at or below its own limit for the whole move (the path is timed by
    whichever joint is slowest relative to its limit). accel: deg/s^2 for the
    fastest joint; slower joints accelerate in proportion, so all joints start
    and stop together. Short moves never reach full speed."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return points[-1:].copy()
    speeds = np.broadcast_to(np.asarray(speed, dtype=float), (5,))
    # Path length in "seconds at full speed": the slowest joint relative to its limit.
    steps = np.max(np.abs(np.diff(points[:, :5], axis=0)) / speeds, axis=1)
    s = np.concatenate([[0.0], np.cumsum(steps)])
    length = s[-1]
    if length < 1e-6:
        return points[-1:].copy()

    v = 1.0                                   # normalized: 1 = every joint at its limit
    a = float(accel) / float(np.max(speeds))  # normalized acceleration (1/s)
    if length < v * v / a:                    # triangle profile: no cruise phase
        v = float(np.sqrt(length * a))
    t_acc = v / a
    duration = length / v + t_acc
    n = max(1, int(np.ceil(duration / tick)))
    t = np.arange(1, n + 1) * (duration / n)

    along = np.where(
        t < t_acc, 0.5 * a * t ** 2,
        np.where(t <= duration - t_acc,
                 0.5 * a * t_acc ** 2 + v * (t - t_acc),
                 length - 0.5 * a * (duration - t) ** 2))
    along = np.clip(along, 0.0, length)
    along[-1] = length
    return np.column_stack([np.interp(along, s, points[:, j]) for j in range(points.shape[1])])


def resample(points, arm_step, grip_step):
    """Points along the path, consecutive ones at most one step apart."""
    out = [points[0].copy()]
    scale = np.append(np.full(5, arm_step), grip_step)
    for p in points[1:]:
        while True:
            last = out[-1]
            ratio = np.max(np.abs(p - last) / scale)
            if ratio <= 1.0:
                break
            out.append(last + (p - last) / ratio)
    if np.max(np.abs(points[-1] - out[-1])) > 1e-9:
        out.append(points[-1].copy())
    return np.asarray(out)


class HardwareExecutor:

    def __init__(self, robot: RobotControl, config):
        self.robot = robot
        ex = config["execution"]
        self.tick = float(ex["tick_s"])
        speed = ex.get("max_joint_speed_deg_s") or HW_CONFIG["safety"]["max_joint_velocity_deg"]
        self.arm_step = float(speed) * self.tick
        self.grip_step = float(ex["gripper_speed_pct_s"]) * self.tick
        self.ex = ex
        self.grip_floor = None        # holding an object: never command looser than this
        self.history = []             # arm commands sent, for retreating after a missed grasp
        self.speed = float(speed)
        # Smooth motion: accelerate/decelerate every move; slower final moves
        # onto the object and into the tray (accuracy); split at sim waypoints.
        self.accel = float(ex.get("max_joint_accel_deg_s2", 60.0))
        # Per-joint limits [pan, lift, elbow, wrist flex, roll]: the shoulder
        # lift carries the whole arm and only reaches ~13 deg/s on the real
        # robot (2026-12-09 logs); a single limit let it fall 17-19 deg behind.
        per_joint = ex.get("joint_speed_deg_s")
        self.joint_speeds = (np.minimum(np.asarray(per_joint, dtype=float), self.speed)
                             if per_joint else np.full(5, self.speed))
        self.fine_speed = float(ex.get("fine_speed_deg_s", min(12.0, self.speed)))
        self.fine_speeds = np.minimum(self.joint_speeds, self.fine_speed)
        self.pause_steps = int(ex.get("waypoint_pause_steps", 10))
        # Sag correction found at the last waypoint. It is kept on every later
        # command (also while the gripper closes) and updated at each waypoint.
        self.correction = np.zeros(5)
        self.log = []                 # per tick: time, intended command (6), measured (6)

    # ------------------------------------------------------------------

    def state(self):
        """Arm state in the simulation's convention: [5 deg, gripper %].
        hardware_parameters.yaml signs/offsets: model = hardware * sign + offset.

        Non-blocking: uses the latest /arm_state (robot_node publishes it at
        10 Hz) instead of RobotControl.feedback(), which waits 0.1 s. Two such
        waits per command made each 0.1 s command tick take ~0.34 s, so the
        arm moved at ~7 deg/s in stop-and-go jumps instead of the set speed."""
        rclpy.spin_once(self.robot, timeout_sec=0.0)
        if self.robot.state is None:
            raise RuntimeError("No robot feedback")
        if time.monotonic() - self.robot.last_feedback > HW_CONFIG["ros"]["feedback_timeout"]:
            raise RuntimeError("Robot feedback lost")
        return to_model(self.robot, self.robot.state.copy())

    def send(self, command, check=True):
        command = np.asarray(command, dtype=float).copy()
        if self.grip_floor is not None:
            command[5] = max(command[5], self.grip_floor)
        command[5] = float(np.clip(command[5], 0.0, 100.0))

        if check:
            self.robot.validate(np.radians(command[:5]))   # model + hardware joint limits
        hardware = command.copy()
        hardware[:5] = self.robot.hardware_angles(np.radians(command[:5] + self.correction))
        self.robot.publisher.publish(
            self.robot_msg(hardware)
        )
        self.last_command = command

    @staticmethod
    def robot_msg(command):
        from std_msgs.msg import Float64MultiArray
        msg = Float64MultiArray()
        msg.data = [float(v) for v in command]
        return msg

    def check_tracking(self, since):
        error = np.max(np.abs(self.state()[:5] - self.last_command[:5]))
        if error <= self.ex["tracking_abort_deg"]:
            return None
        since = since or time.monotonic()
        if time.monotonic() - since > self.ex["tracking_abort_time_s"]:
            raise FetchAborted(f"arm is {error:.1f} deg from its command (collision or stall)")
        return since

    def pace(self):
        """Playback rate 0..1 from how far the arm lags its command.

        The lift raising the loaded arm against gravity manages only ~7 deg/s
        (2026-12-09 tick logs), below its planned speed: without pacing the lag
        grows past tracking_abort_deg and the fetch stops. Here the path slows
        down while any joint is more than pace_slow_deg behind, to
        pace_min_rate at pace_hold_deg, so the arm catches up. The path itself
        is unchanged, only how fast it is played. A real collision still
        aborts: at pace_min_rate the command keeps creeping on, so the lag of
        a blocked joint reaches tracking_abort_deg within a few seconds."""
        slow = float(self.ex.get("pace_slow_deg", 0.0))
        if slow <= 0.0:
            return 1.0
        hold = float(self.ex.get("pace_hold_deg", slow + 5.0))
        floor = float(self.ex.get("pace_min_rate", 0.15))
        try:
            lag = float(np.max(np.abs(self.state()[:5] - self.last_command[:5])))
        except RuntimeError:
            return 1.0
        if lag <= slow:
            return 1.0
        return float(np.clip(1.0 - (lag - slow) / max(hold - slow, 1e-6), floor, 1.0))

    def stream(self, samples, record=True, check=True):
        """Send the samples at a fixed tick rate (deadline-based, so time spent
        reading feedback does not stretch the tick). Normally one sample per
        tick; while the arm lags, fractional steps between samples (pace())."""
        samples = np.asarray(list(samples), dtype=float)
        if len(samples) == 0:
            return
        off_since = None
        deadline = time.monotonic()
        s, last, slowest = 0.0, len(samples) - 1, 1.0
        while True:
            i = int(np.floor(s))
            if i >= last:
                sample = samples[last]
            else:
                f = s - i
                sample = (1.0 - f) * samples[i] + f * samples[i + 1]
            self.send(sample, check=check)
            if record:
                self.history.append(self.last_command.copy())
            deadline += self.tick
            self.robot.wait(max(0.0, deadline - time.monotonic()))
            self.record()
            off_since = self.check_tracking(off_since)
            if s >= last:
                break
            rate = self.pace()
            slowest = min(slowest, rate)
            s = min(s + rate, float(last))
        if slowest < 0.95:
            print(f"[arm] slowed to {slowest * 100:.0f}% for a lagging joint", flush=True)

    def record(self):
        try:
            measured = self.state()
        except RuntimeError:
            return
        self.log.append([time.monotonic(), *self.last_command, *measured])

    def save_log(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joints = ["pan", "lift", "elbow", "wrist_flex", "roll", "gripper"]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t"] + [f"cmd_{j}" for j in joints] + [f"meas_{j}" for j in joints])
            t0 = self.log[0][0] if self.log else 0.0
            for row in self.log:
                w.writerow([f"{row[0] - t0:.2f}"] + [f"{v:.2f}" for v in row[1:]])
        print(f"[arm] tick log: {path}", flush=True)

    # ------------------------------------------------------------------

    def settle_arm(self, target):
        target = np.asarray(target, dtype=float)
        tol = self.ex["settle_tolerance_deg"]
        gain = self.ex["gravity_correction_gain"]
        limit = self.ex["gravity_correction_max_deg"]
        end = time.monotonic() + self.ex["settle_timeout_s"]

        while time.monotonic() < end:
            error = target[:5] - self.state()[:5]
            if np.max(np.abs(error)) <= tol:
                print(f"[arm] waypoint reached: joint errors {np.round(error, 1)} deg, "
                      f"sag correction {np.round(self.correction, 1)}", flush=True)
                return
            self.correction = np.clip(self.correction + gain * error, -limit, limit)
            self.send(target)
            self.robot.wait(0.3)
            self.record()

        error = np.max(np.abs(target[:5] - self.state()[:5]))
        if error > self.ex["tracking_abort_deg"]:
            raise FetchAborted(f"arm did not reach its waypoint (error {error:.1f} deg)")
        print(f"[arm] waypoint reached within {error:.1f} deg (continuing)", flush=True)

    def home_gripper(self):
        """Back home, set the jaw to execution.home_gripper_pct (2026-12-10: the
        user's hand-set home, 4.7 % = nearly closed). The plan ends with the jaw
        open from the release; the arm joints stay where they are. Not set = off."""
        target = self.ex.get("home_gripper_pct")
        if target is None:
            return
        self.grip_floor = None
        end = self.last_command.copy()
        end[5] = float(target)
        print(f"[arm] home: gripper to {end[5]:.1f} %", flush=True)
        self.stream(resample(np.array([self.last_command.copy(), end]), self.arm_step, self.grip_step))
        self.settle_gripper(end[5], False)

    def settle_gripper(self, target, closing):
        """Wait for the jaw. When closing, detect the stall on the object."""
        last, still_since = self.state()[5], None
        end = time.monotonic() + 3.0

        while time.monotonic() < end:
            self.robot.wait(0.1)
            now = self.state()[5]
            if abs(now - target) <= 2.0:
                break
            if abs(now - last) < 0.5:
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.5:
                    break
            else:
                still_since = None
            last = now

        measured = self.state()[5]
        if not closing:
            return

        if measured < self.ex["empty_grasp_pct"]:
            raise GraspMissed(f"gripper closed to {measured:.1f} % with nothing in it")

        if measured - target > 3.0:
            # Stalled on the object: squeeze a bit tighter than where it stopped.
            # The grip force follows the gap between where the jaw stopped and
            # the command (the command cannot go below 0 %, so a small object
            # gets a smaller gap). execution.grip_strength scales that gap per
            # object (2026-12-09: Reese's 0.9 = 10 % softer); others 1.0, as before.
            scale = float((self.ex.get("grip_strength") or {}).get(
                getattr(self, "target_name", None), 1.0))
            squeeze = scale * min(self.ex["grip_squeeze_pct"], measured)
            self.grip_floor = max(0.0, measured - squeeze)
            print(f"[grip] object held at {measured:.1f} %, holding command "
                  f"{self.grip_floor:.1f} %"
                  + (f" (grip strength {scale * 100:.0f} %)" if scale != 1.0 else ""), flush=True)
            self.send(self.last_command)

    # ------------------------------------------------------------------

    def move_direct(self, target):
        """Plain joint-space move (used for the ready-pose prelude).

        Only the target is limit-checked: the path is a straight line from where
        the arm physically is, so it can only be near a limit where it starts."""
        start = self.state()
        target = np.asarray(target, dtype=float)
        self.robot.validate(np.radians(target[:5]))
        points = resample(np.vstack([start, target]), self.arm_step, self.grip_step)
        self.stream(time_profile(points, self.joint_speeds, self.accel, self.tick),
                    record=False, check=False)
        self.settle_arm(target)

    def retreat(self):
        """After a missed grasp: open, then reverse the path that led here."""
        print("[arm] retreating along the approach path", flush=True)
        self.grip_floor = None
        opened = self.last_command.copy()
        # open gradually (the driver clamps big jumps anyway)
        self.stream(resample(np.vstack([opened, np.append(opened[:5], 100.0)]),
                             self.arm_step, self.grip_step), record=False)
        self.robot.wait(0.5)
        back = [np.append(c[:5], 100.0) for c in reversed(self.history)]
        if back:
            self.stream(back, record=False)
            self.settle_arm(back[-1])

    def report_grasp_pose(self, planned):
        """How far the real gripper is from the planned grasp point (from joint angles)."""
        measured = self.state()
        p_plan = grasp_position(np.radians(planned[:5]))
        p_real = grasp_position(np.radians(measured[:5]))
        d = (p_real - p_plan) * 1000
        print(f"[probe] joints planned {np.round(planned[:5], 1)}  measured "
              f"{np.round(measured[:5], 1)}", flush=True)
        print(f"[probe] gripper vs plan (mm): forward {d[0]:+.0f}, left {d[1]:+.0f}, "
              f"up {d[2]:+.0f}  (total {np.linalg.norm(d):.0f} mm)", flush=True)

    def execute(self, plan, probe=False, log_path=None):
        """probe=True: stop at the grasp pose with the jaws open, hold for
        execution.probe_hold_s, report the position error, then back out."""
        self.robot.check_permission()
        self.grip_floor = None
        self.target_name = getattr(plan, "target", None)    # for per-object grip strength
        self.history = []
        self.correction = np.zeros(5)
        self.log = []
        self.last_command = self.state()
        try:
            return self._execute(plan, probe)
        finally:
            if log_path is not None and self.log:
                self.save_log(log_path)

    def samples_for(self, segments, index):
        """Command samples for one segment. Arm moves get a smooth speed
        profile; the move right before the gripper acts (onto the object,
        into the tray) runs at the slower fine speed."""
        kind, seg = segments[index]
        if kind == "gripper":
            return resample(seg, self.arm_step, self.grip_step)
        before_gripper = index + 1 < len(segments) and segments[index + 1][0] == "gripper"
        speeds = self.fine_speeds if before_gripper else self.joint_speeds
        return time_profile(seg, speeds, self.accel, self.tick)

    def _execute(self, plan, probe):

        segments = split_segments(plan.commands, pause_steps=self.pause_steps)
        samples = [self.samples_for(segments, i) for i in range(len(segments))]
        if plan.prelude is not None:
            self.robot.validate(np.radians(plan.prelude[:5]))
        for _, seg in segments:
            for sample in seg:
                # Whole plan must pass the joint-limit checks before anything moves.
                self.robot.validate(np.radians(sample[:5]))
        n_samples = sum(len(s) for s in samples)
        print(f"[arm] executing {len(segments)} moves, ~{n_samples * self.tick:.0f} s of motion "
              f"(joint limits {np.round(self.joint_speeds).astype(int).tolist()} deg/s, "
              f"{self.fine_speed:.0f} deg/s near the object/tray, "
              f"accel {self.accel:.0f} deg/s^2)", flush=True)

        try:
            if plan.prelude is not None:
                print("[arm] moving to the ready pose first", flush=True)
                self.move_direct(plan.prelude)
            else:
                # The plan starts where the arm is; make sure that is still true.
                drift = np.max(np.abs(self.state()[:5] - plan.start_arm[:5]))
                if drift > 3.0:
                    raise FetchAborted(f"arm moved {drift:.1f} deg since planning")

            grasped = False
            for index, ((kind, seg), seg_samples) in enumerate(zip(segments, samples)):
                if kind == "gripper":
                    closing = seg[-1][5] < seg[0][5]
                    if closing and not grasped:
                        self.report_grasp_pose(seg[0])
                        if probe:
                            hold = float(self.ex.get("probe_hold_s", 20.0))
                            print(f"[probe] holding at the grasp pose for {hold:.0f} s, "
                                  "jaws open", flush=True)
                            self.robot.wait(hold)
                            self.report_grasp_pose(seg[0])
                            self.retreat()
                            return "probed"
                    if not closing:
                        self.grip_floor = None          # releasing the object
                    self.stream(seg_samples)
                    self.settle_gripper(seg[-1][5], closing and not grasped)
                    grasped = grasped or closing
                else:
                    self.stream(seg_samples)
                    # Exact arrival matters before the gripper acts and at the
                    # end; in between, the next move simply starts.
                    if index + 1 == len(segments) or segments[index + 1][0] == "gripper":
                        self.settle_arm(seg[-1])
            self.home_gripper()
            return "done"

        except GraspMissed:
            self.retreat()
            raise
        except (FetchAborted, RuntimeError, KeyboardInterrupt):
            self.robot.hold()
            raise
