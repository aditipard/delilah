"""Digital twin: plan the real pick-and-place by running the MuJoCo simulation.

The vision system says where the objects are on the real table. We build the
same simulation scene the team validated (simulation/), put the objects there,
start the simulated arm from the real arm's pose, and run the unchanged
PickAndPlace controller. If the simulated pick-and-place passes all of its
physics checks (no collisions, object not disturbed, both jaws in contact,
object lifted, placed in the bin area and released), the arm commands it used
are returned as the plan for the real arm.

Joint values are in the real robot's convention throughout (degrees and
gripper %), because lekiwi_sim already uses that convention.
"""

import contextlib
import math
from pathlib import Path

import numpy as np
import yaml

from control.learned_pick_and_place import LearnedPickAndPlace
from kinematics.forward_kinematics import (JOINT_LIMITS, grasp_position, grasp_transform,
                                          joint_positions)
from plan_memory import PlanMemory
from simulation.simulator import DelilahSimulator, load_configuration


ROOT = Path(__file__).resolve().parent


def load_fetch_config():
    return yaml.safe_load((ROOT / "config" / "fetch.yaml").read_text())


class TwinPlan:
    def __init__(self, success, commands, start_arm, prelude, message,
                 grasp=None, delivery=None):
        self.success = success
        self.commands = commands      # (N, 6) [deg x5, gripper %], one row per sim step
        self.start_arm = start_arm    # (6,) where the twin started
        self.prelude = prelude        # (6,) or None: move the real arm here first
        self.message = message
        self.grasp = grasp            # grasp candidate the simulation used (or None)
        self.delivery = delivery      # verified tray delivery (or None)
        # Set by DigitalTwin.plan, used to learn from the real execution.
        self.target = None
        self.center = None
        self.yaw = None
        self.learned = False          # True if the plan came from the plan memory


_LIMITS_NARROWED = False


def narrow_joint_limits(margin_deg):
    """Plan inside the hardware safety margin (RobotControl.validate keeps 2 deg
    from every limit). JOINT_LIMITS is one shared array used by IK, the motion
    planner and the collision checker, so narrowing it in place makes every
    twin plan hardware-legal. Only affects this process, never the files."""
    global _LIMITS_NARROWED
    if _LIMITS_NARROWED or margin_deg <= 0:
        return
    JOINT_LIMITS[:, 0] += np.radians(margin_deg)
    JOINT_LIMITS[:, 1] -= np.radians(margin_deg)
    _LIMITS_NARROWED = True


def hardware_joints():
    return yaml.safe_load((ROOT / "config" / "hardware_parameters.yaml").read_text())["joints"]


def hardware_mapping():
    joints = hardware_joints()
    return np.array(joints["signs"], dtype=float), np.array(joints["offsets_deg"], dtype=float)


_ROLL_LIMITED = False


class DigitalTwin:

    def __init__(self, config=None):
        self.config = config or load_fetch_config()
        narrow_joint_limits(float(self.config["twin"].get("joint_limit_margin_deg", 2.5)))
        self.limit_wrist_roll()

        # Plan grasps that tolerate the real arm's positioning error.
        from control import adaptive_grasp
        tolerance = self.config["twin"].get("grasp_tolerance")
        adaptive_grasp.TOLERANCE = tolerance if tolerance and tolerance.get("enabled", True) else None
        if adaptive_grasp.TOLERANCE:
            print(f"[twin] real-arm grasp tolerance: fixed-jaw gap "
                  f"{[round(c * 1000) for c in tolerance['jaw_clearance_m']]} mm, fingertips "
                  f"{tolerance['tip_above_table_m'] * 1000:.0f} mm above the table, at least "
                  f"{tolerance['min_jaw_overlap_m'] * 1000:.0f} mm into the object", flush=True)
        objects, self.environment = load_configuration()
        self.objects = objects["objects"]
        self.aliases = objects["aliases"]

        robot = yaml.safe_load(
            (ROOT / "config" / "robot_parameters.yaml").read_text()
        )
        # The sim's base frame is the world frame raised by this much (no rotation).
        self.base_height = float(robot["base_origin_height"])

        calib = yaml.safe_load(
            open(self.config["vision"]["calib_yaml"])
        )
        self.camera_xy = np.asarray(calib["T_base_cam"], dtype=float)[:2, 3]

        # Learned plan memory (plan_memory.py): reuse and adapt verified plans.
        self.memory = PlanMemory(self.config.get("learning"))
        if self.memory.enabled:
            known = self.memory.summary()
            print(f"[learn] plan memory {self.memory.path}: "
                  + (", ".join(f"{k} {v['successes']}/{v['examples']} ok, {v['recipes']} grasps"
                               for k, v in sorted(known.items())) or "empty"), flush=True)

    # ------------------------------------------------------------------
    # Vision -> object placements
    # ------------------------------------------------------------------

    def canonical(self, name):
        name = name.strip().lower()
        return self.aliases.get(name, name)

    def facing_angle(self, name, width):
        """Angle (rad) between the item's long side and the line across the
        camera's view, chosen to explain the visible width. 0 = wide face
        toward the camera, 90 deg = edge-on. None if it cannot be told."""
        length, depth = self.objects[name]["dimensions"][:2]
        if width is None or width <= 0 or abs(length - depth) < 0.01:
            return None
        # Coarse classes: bounding boxes are not precise enough for more.
        # Near-ties go to the plain facing / edge-on cases.
        best = None
        for degrees in (0, 90, 30, 60):
            t = math.radians(degrees)
            error = abs(length * math.cos(t) + depth * math.sin(t) - width)
            if best is None or error < best[0] - 0.003:
                best = (error, t)
        return best[1]

    def object_center(self, name, xy, yaw=None, width=None):
        """Footprint center (base frame) and yaw for a point reported by vision."""
        xy = np.asarray(xy, dtype=float)[:2]
        ray = xy - self.camera_xy
        ray /= max(np.linalg.norm(ray), 1e-9)
        across = math.atan2(ray[1], ray[0]) + math.pi / 2

        offset = self.config["vision"]["center_offset_m"].get(name, 0.0)
        turned = self.facing_angle(name, width)

        if yaw is not None and abs(yaw) > 1e-6:
            pass                              # orientation from a segmentation mask
        elif turned is not None:
            yaw = across + turned
            if offset > 0:
                # half of the footprint seen along the viewing ray
                length, depth = self.objects[name]["dimensions"][:2]
                offset = (length * math.sin(turned) + depth * math.cos(turned)) / 2
        else:
            # Nothing to go on: assume the item faces the camera.
            yaw = across

        # Per-object fixed shift in the arm-base frame (x forward, y left), from
        # where the real jaws were seen to land (vision.aim_shift_m, 2026-12-10).
        shift = np.asarray((self.config["vision"].get("aim_shift_m") or {}).get(name, [0.0, 0.0]),
                           dtype=float)[:2]
        return xy + offset * ray + shift, yaw

    def in_workspace(self, xy):
        ws = self.config["vision"]["workspace"]
        return (
            ws["x"][0] <= xy[0] <= ws["x"][1]
            and ws["y"][0] <= xy[1] <= ws["y"][1]
        )

    def radius(self, name):
        length, width, _ = self.objects[name]["dimensions"]
        return float(np.hypot(length, width) / 2)

    def placement(self, name, center_base, yaw):
        height = self.objects[name]["dimensions"][2]
        support = self.environment["simulation"]["support_z_world"]
        return {
            # base -> world is a pure vertical shift; objects rest on the table
            "position": np.array([
                center_base[0], center_base[1], support + height / 2
            ]),
            "yaw": float(yaw),
            "radius": self.radius(name),
        }

    def inside_tray(self, xy, margin):
        tray = self.environment["tray"]
        center = np.asarray(tray["center_world"])
        half = np.array([tray["length"], tray["width"]]) / 2 + margin
        return bool(np.all(np.abs(np.asarray(xy) - center) <= half))

    def footprint(self, name, p):
        """Table footprint corners (4x2) of a placement."""
        length, width = self.objects[name]["dimensions"][:2]
        c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
        axes = np.array([[c, s], [-s, c]])
        half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2]
        return p["position"][:2] + half @ axes

    @staticmethod
    def footprints_overlap(a, b):
        """Separating-axis test for two convex quads (4x2 corner arrays)."""
        for poly in (a, b):
            for i in range(4):
                edge = poly[(i + 1) % 4] - poly[i]
                axis = np.array([-edge[1], edge[0]])
                pa, pb = a @ axis, b @ axis
                if pa.max() <= pb.min() or pb.max() <= pa.min():
                    return False
        return True

    def separate(self, name, p, placements, step=0.002, gap=0.002, limit=0.06):
        """Move placement p away from the placed objects its footprint overlaps
        (vision's estimate of footprint centre and turn is off by ~1-2 cm, so
        two objects standing close can come out overlapping, which the
        simulation cannot start from). Returns the distance moved."""
        start = p["position"][:2].copy()
        for _ in range(int(limit / step)):
            mine = self.footprint(name, p)
            hits = [q for o, q in placements.items()
                    if self.footprints_overlap(mine, self.footprint(o, q))]
            if not hits:
                break
            push = sum(p["position"][:2] - q["position"][:2] for q in hits)
            if np.linalg.norm(push) < 1e-9:
                push = p["position"][:2] - self.camera_xy
            p["position"][:2] += step * push / np.linalg.norm(push)
        # a little air between them
        p["position"][:2] += 0.0 if np.allclose(p["position"][:2], start) else (
            gap * (p["position"][:2] - start) / np.linalg.norm(p["position"][:2] - start))
        return float(np.linalg.norm(p["position"][:2] - start))

    def build_placements(self, target, target_xy, target_yaw, scene_items,
                         target_width=None):
        """scene_items: {name: [x, y, conf, width_m]} raw vision points for other items."""
        center, yaw = self.object_center(target, target_xy, target_yaw, target_width)
        placements = {target: self.placement(target, center, yaw)}
        notes = []
        twin_cfg = self.config["twin"]
        same_object = float(twin_cfg.get("same_object_m", 0.03))
        clearance = float(getattr(self, "clearance", 0.0))

        parked = 0
        for name in self.objects:
            if name == target:
                continue

            seen = scene_items.get(name)
            if seen is not None:
                c, y = self.object_center(
                    name, seen[:2], width=seen[3] if len(seen) > 3 else None)
                p = self.placement(name, c, y)
                # Before 2026-12-09 any detection whose circle overlapped a
                # placed object's was dropped, so a neighbour 5 cm away (tissues
                # beside the sunflower) vanished from the plan and the arm hit
                # it. Now only a second label on the same spot (one object seen
                # as two classes) is dropped; a real neighbour is kept and, if
                # its estimated footprint overlaps, nudged clear.
                twin_of = next(
                    (o for o, q in placements.items()
                     if np.linalg.norm(p["position"][:2] - q["position"][:2]) < same_object),
                    None)
                if twin_of is not None:
                    notes.append(
                        f"ignored {name} detection at {np.round(c, 3)}: same spot as "
                        f"the {twin_of}, so one object labelled twice"
                        + (" (check vision: is the target really the "
                           f"{target}?)" if twin_of == target else ""))
                elif self.inside_tray(c, p["radius"]) or c[0] < 0.10:
                    notes.append(f"ignored implausible {name} detection at {np.round(c, 3)}")
                else:
                    moved = self.separate(name, p, placements)
                    p["clearance"] = clearance
                    placements[name] = p
                    notes.append(
                        f"obstacle {name} at {np.round(p['position'][:2], 3)}"
                        + (f" (nudged {moved * 1000:.0f} mm off an overlap)" if moved > 5e-4 else "")
                        + (f", kept {clearance * 1000:.0f} mm clear" if clearance > 0 else ""))
                    continue

            # Not seen: park it far away from the robot so it plays no part.
            p = self.placement(name, [2.0 + 0.4 * parked, 3.0], 0.0)
            placements[name] = p
            parked += 1

        return placements, center, notes

    # ------------------------------------------------------------------
    # Planning
    def limit_wrist_roll(self):
        """Plan only inside the servo ranges the arm was calibrated in.

        The calibration touches cover a limited set of arm shapes (servo wrist
        flex ~20..70, wrist roll 0..13): outside them the offsets are poorly
        known and grasps land centimetres off. twin.calibrated_servo_range_deg
        gives those ranges per joint in servo degrees; they are converted to
        model degrees with the current offsets.

        twin.calibrated_range_scope:
          grasp  only the grasp pose must be inside the ranges (that is where
                 centimetres matter); approach, carrying and the tray delivery
                 may use the full joint range.
          all    every pose of the plan stays inside (the behaviour before
                 2026-12-09; it rules out the dino's top-down grasp, whose
                 path needs servo wrist flex down to ~-11 and up to ~87).
        The ready pose is moved inside the ranges either way."""
        global _ROLL_LIMITED
        from control import adaptive_grasp
        ranges = dict(self.config["twin"].get("calibrated_servo_range_deg") or {})
        scope = str(self.config["twin"].get("calibrated_range_scope", "all")).lower()
        if hardware_joints().get("roll_calibrated") and "wrist_roll" in ranges:
            # The roll offset was measured directly (calibrate_roll.py), so it
            # is valid over the whole roll range, not only where the touches were.
            del ranges["wrist_roll"]
            print("[twin] wrist_roll offset measured directly: full roll range allowed", flush=True)
        names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
        signs, offsets = hardware_mapping()
        ready = list(self.config["twin"]["ready_pose_deg"])
        grasp_ranges = np.tile([-np.inf, np.inf], (5, 1))
        for name, hw in ranges.items():
            j = names.index(name)
            lo, hi = sorted(np.asarray(hw, dtype=float) * signs[j] + offsets[j])
            if scope == "grasp":
                grasp_ranges[j] = np.radians([lo, hi])
            elif not _ROLL_LIMITED:
                JOINT_LIMITS[j, 0] = max(JOINT_LIMITS[j, 0], np.radians(lo))
                JOINT_LIMITS[j, 1] = min(JOINT_LIMITS[j, 1], np.radians(hi))
            if not lo <= ready[j] <= hi:
                ready[j] = round(float(np.clip(ready[j], lo + 2.0, hi - 2.0)), 1)
            where = "at the grasp" if scope == "grasp" else "everywhere"
            print(f"[twin] {name} limited {where} to servo {hw[0]}..{hw[1]} deg "
                  f"(model {lo:.0f}..{hi:.0f})", flush=True)
        _ROLL_LIMITED = True
        self.grasp_ranges = grasp_ranges if scope == "grasp" else None
        adaptive_grasp.GRASP_JOINT_RANGES = self.grasp_ranges
        adaptive_grasp.STRAIGHT_DOWN = set(self.config["twin"].get("straight_down_grasp") or [])
        roll = self.config["twin"].get("straight_down_wrist_roll_deg")
        adaptive_grasp.STRAIGHT_DOWN_ROLL = (None if roll is None else
                                             float(np.radians(float(roll) * signs[4] + offsets[4])))
        self.config["twin"]["ready_pose_deg"] = ready

    @contextlib.contextmanager
    def grasp_limits(self):
        """Temporarily narrow the shared JOINT_LIMITS to the calibrated ranges
        (scope "grasp") while grasp candidates are solved, so every grasp
        planner (search, tissue box planner, memory) searches inside them."""
        if self.grasp_ranges is None:
            yield
            return
        saved = JOINT_LIMITS.copy()
        JOINT_LIMITS[:, 0] = np.maximum(JOINT_LIMITS[:, 0], self.grasp_ranges[:, 0])
        JOINT_LIMITS[:, 1] = np.minimum(JOINT_LIMITS[:, 1], self.grasp_ranges[:, 1])
        try:
            yield
        finally:
            JOINT_LIMITS[:] = saved

    def grasp_in_range(self, candidate):
        """True if the candidate's grasp pose is inside the calibrated ranges."""
        if self.grasp_ranges is None:
            return True
        q = np.asarray(candidate["q_grasp"], dtype=float)
        return bool(np.all((q >= self.grasp_ranges[:, 0]) & (q <= self.grasp_ranges[:, 1])))

    # ------------------------------------------------------------------

    def plan(self, target, target_xy, target_yaw=None, scene_items=None,
             real_arm=None, view=False, target_width=None):
        """Plan; for a twin.straight_down_grasp object, the vertical untwisted
        grasp first, and only when none is found (usually a tall neighbour
        within ~11 cm) the tilted grasps as well (2026-12-10, user's choice)."""
        from control import adaptive_grasp
        args = (target, target_xy, target_yaw, scene_items, real_arm, view, target_width)
        if target not in adaptive_grasp.STRAIGHT_DOWN:
            return self.plan_with_ladder(*args)
        plan = self.plan_with_ladder(*args)
        if plan.success or "could not find a safe" not in plan.message:
            return plan
        print(f"[twin] no straight-down grasp for the {target}; trying tilted grasps "
              "(a neighbour is too close for the vertical gripper)", flush=True)
        adaptive_grasp.STRAIGHT_DOWN.discard(target)
        try:
            # Remembered tilted grasps only (seconds); the full tilted search
            # took ~5 min and found nothing where straight-down had failed.
            tilted = self.plan_with_ladder(*args, search=False)
        finally:
            adaptive_grasp.STRAIGHT_DOWN.add(target)
        if tilted.success:
            tilted.message += " (tilted grasp: a neighbour is too close for straight down)"
            print(f"[twin] using a TILTED grasp for the {target}", flush=True)
            return tilted
        return plan

    def plan_with_ladder(self, target, target_xy, target_yaw=None, scene_items=None,
                         real_arm=None, view=False, target_width=None, search=True):
        """Run the simulated pick-and-place and return a TwinPlan.

        twin.obstacle_clearance_m may be a list, largest first, of distances
        the arm keeps from neighbouring objects. With neighbours on the table:
          1. remembered grasps, keeping each distance in turn (seconds each);
          2. only then the slow grasp search, with the smallest distance.
        (A failing search costs ~1 min, so it is not spent on a bigger margin
        when a remembered grasp may fit the smaller one.)"""
        ladder = self.config["twin"].get("obstacle_clearance_m", 0.0) or 0.0
        ladder = [float(c) for c in (ladder if isinstance(ladder, (list, tuple)) else [ladder])]
        args = (target, target_xy, target_yaw, scene_items, real_arm, view, target_width)
        if not scene_items or len(ladder) == 1:
            self.clearance = ladder[0]
            plan = self.plan_once(*args, search=search)
            if not plan.success and "could not find a safe" in plan.message:
                plan.message += self.beyond_tested_reach(target, target_xy)
            return plan

        plan = None
        for clearance in ladder:
            self.clearance = clearance
            plan = self.plan_once(*args, search=False)
            if plan.success or "could not find a safe" not in plan.message:
                return plan
            print(f"[twin] no remembered grasp keeps {clearance * 1000:.0f} mm from the "
                  "neighbouring objects", flush=True)
        if not search:
            return plan
        self.clearance = ladder[-1]
        print(f"[twin] searching for a new grasp keeping {self.clearance * 1000:.0f} mm "
              "from the neighbouring objects", flush=True)
        plan = self.plan_once(*args, learned_phase=False)
        if not plan.success and "could not find a safe" in plan.message:
            # Past the distance the simulation was tested at, the failure is
            # reach, not the neighbours (2026-12-10: the dino at 0.34 was
            # reported "too close" to the Reese's 10 cm away).
            far = self.beyond_tested_reach(target, target_xy)
            close = "" if far else self.close_neighbours(target)
            if far:
                plan.message += far
            elif close:
                plan.message += (f": {close} too close to the {target} for the gripper; "
                                 "move them a few cm apart")
        return plan

    def beyond_tested_reach(self, target, target_xy):
        """': too far ...' when the item is past vision.tested_reach_x_m (the
        farthest x where the simulation still found a grasp), else ''."""
        tested = (self.config["vision"].get("tested_reach_x_m") or {}).get(self.canonical(target))
        x = float(np.asarray(target_xy, dtype=float)[0])
        if tested is None or x <= tested:
            return ""
        pan_x = float(np.asarray(joint_positions(np.zeros(5)))[0][0])
        now, limit = (x - pan_x) * 100, (tested - pan_x) * 100
        return (f": the {target} is too far for its grasp: its near edge is ~{now:.0f} cm in "
                f"front of the arm's turntable centre; it worked in simulation up to "
                f"{limit:.0f} cm (move it about {now - limit:.0f} cm closer)")

    def close_neighbours(self, target, within=0.10):
        """Names (and centre distances) of detected neighbours near the target."""
        placed = getattr(self, "last_placements", None) or {}
        if target not in placed:
            return ""
        c = placed[target]["position"][:2]
        near = sorted(
            (float(np.linalg.norm(p["position"][:2] - c)), n)
            for n, p in placed.items()
            if n != target and p.get("clearance", 0.0) > 0.0)
        return ", ".join(f"the {n} ({d * 100:.0f} cm away)" for d, n in near if d < within)

    def plan_once(self, target, target_xy, target_yaw=None, scene_items=None,
                  real_arm=None, view=False, target_width=None,
                  learned_phase=True, search=True):
        target = self.canonical(target)
        if target not in self.objects:
            return TwinPlan(False, None, None, None, f"unknown object {target}")

        target_xy = np.asarray(target_xy, dtype=float)[:2]
        if not self.in_workspace(target_xy):
            return TwinPlan(False, None, None, None,
                            f"{target} at {target_xy.round(3)} is outside the reachable area")
        reach = (self.config["vision"].get("max_reach_x_m") or {}).get(target)
        if reach is not None and target_xy[0] > reach:
            # Say it the way it is measured on the table: from the centre of
            # the arm's turntable (pan axis, 6.7 cm in front of the arm-base
            # frame origin) to the item's near edge (where vision aims).
            pan_x = float(np.asarray(joint_positions(np.zeros(5)))[0][0])
            now = (target_xy[0] - pan_x) * 100
            limit = (reach - pan_x) * 100
            return TwinPlan(False, None, None, None,
                            f"{target} is too far for its grasp: its near edge is ~{now:.0f} cm "
                            f"in front of the arm's turntable centre; move it to under "
                            f"{limit:.0f} cm (about {now - limit:.0f} cm closer)")

        placements, center, notes = self.build_placements(
            target, target_xy, target_yaw, scene_items or {}, target_width
        )
        self.last_placements = placements
        yaw_deg = math.degrees(placements[target]["yaw"])
        print(f"[twin] {target}: vision {target_xy.round(3)} -> center {center.round(3)}, "
              f"yaw {yaw_deg:.0f} deg (visible width {target_width})", flush=True)
        for note in notes:
            print(f"[twin] {note}", flush=True)

        dims = list(self.objects[target]["dimensions"])
        center_xy = np.asarray(placements[target]["position"][:2], dtype=float).copy()
        object_yaw = float(placements[target]["yaw"])

        def finish(plan, learned=False):
            plan.target, plan.center, plan.yaw, plan.learned = (
                target, center_xy, object_yaw, learned)
            return plan

        def learn(plan, learned):
            """Every simulated attempt that got as far as choosing a grasp is an example."""
            if plan.grasp is None:
                return
            if not plan.success and len(notes) and any("obstacle" in n for n in notes):
                # With neighbours around, a failure may be theirs (no room),
                # not the grasp's: learning it would wrongly mark the grasp
                # bad for this spot when the table is clear.
                return
            try:
                self.memory.record(target, dims, center_xy, object_yaw, plan.grasp,
                                   plan.delivery,
                                   "sim_success" if plan.success else "sim_failure",
                                   note="predicted" if learned else "search")
            except Exception as error:      # learning must never stop planning
                print(f"[learn] could not store the example: {error}", flush=True)

        def delivery_source(grasp):
            try:
                recipe = (self.memory.recipe_key(dims, center_xy[0], center_xy[1], object_yaw,
                                                 grasp["q_grasp"]) if grasp is not None else None)
                return self.memory.deliveries(target, dims, recipe)
            except Exception as error:
                print(f"[learn] remembered deliveries unavailable: {error}", flush=True)
                return []

        failed = set()      # candidates that failed in an earlier attempt

        # 1. Learned phase: try the grasps the plan memory predicts for this pose.
        learning = self.config.get("learning") or {}
        try:
            ranked = self.memory.rank(target, dims, center_xy, object_yaw)
        except Exception as error:
            print(f"[learn] plan memory unavailable ({error}); full grasp search", flush=True)
            ranked = []
        if not learned_phase:
            pass
        elif ranked:
            for r in ranked:
                print(f"[learn] predicted grasp {r['recipe']}: expected reward {r['score']:+.2f} "
                      f"(evidence {r['support']:.2f}, nearest verified plan "
                      f"{r['distance_m'] * 100:.1f} cm away)", flush=True)
            learned_candidates = {}
            for attempt in range(1, int(learning.get("predicted_attempts", 2)) + 1):
                plan = self.attempt(target, placements, real_arm, view, learned_candidates,
                                    failed, learned=(ranked, center_xy, object_yaw, dims),
                                    delivery_source=delivery_source)
                learn(plan, True)
                if plan.success:
                    print("[learn] predicted grasp verified in simulation", flush=True)
                    return finish(plan, learned=True)
                if plan.message == "no candidates left":
                    break
                print(f"[learn] predicted grasp attempt {attempt} failed in simulation",
                      flush=True)
            print("[learn] no predicted grasp passed; running the full grasp search", flush=True)
        elif self.memory.enabled and search:
            print(f"[learn] no verified {target} grasp remembered near here yet; "
                  "running the full grasp search (the result will be learned)", flush=True)

        # 2. Full grasp search (the original planner), also learned from.
        if not search:
            return finish(TwinPlan(False, None, None, None,
                                   "simulation could not find a safe pick-and-place"))
        attempts = int(self.config["twin"].get("max_attempts", 4))
        # Quick search first (few grasp candidates, seconds); only if every
        # attempt fails, search the planner's full 40 candidates.
        quick = int(self.config["twin"].get("max_candidates", 40))
        caps = [quick, 40] if quick < 40 else [quick]

        from control import adaptive_grasp
        for cap in caps:
            adaptive_grasp.MAX_CANDIDATES = cap
            candidates = {}     # grasp candidates are computed once per search and reused
            for attempt in range(1, attempts + 1):
                plan = self.attempt(target, placements, real_arm, view, candidates, failed,
                                    delivery_source=delivery_source)
                learn(plan, False)
                if plan.success:
                    return finish(plan)
                if plan.message == "no candidates left":
                    break
                print(f"[twin] attempt {attempt} failed; trying the next grasp", flush=True)
            if cap != caps[-1]:
                print(f"[twin] no plan from the quick search ({cap} grasps); "
                      "searching all 40", flush=True)

        return finish(TwinPlan(False, None, None, None,
                               "simulation could not find a safe pick-and-place"))

    @staticmethod
    def candidate_key(candidate):
        return tuple(np.round(np.asarray(candidate["q_grasp"], dtype=float), 4))

    def learned_candidates(self, controller, ranked, center, yaw, dims):
        """Grasp candidates from remembered plans, adapted to the new object pose.

        For each predicted recipe, the nearest verified grasp is turned and
        moved with the object (plan_memory.moved_grasp), then the inverse
        kinematics is solved again starting from the remembered joint angles.
        The result goes through the same collision and path checks as any
        searched grasp (PickAndPlace.check_grasp_candidate) and then through
        the full physics simulation."""
        from control import adaptive_grasp
        planner = controller.grasp_planner
        out = []
        for rank, r in enumerate(ranked, 1):
            template = r["template"]
            straight = template["object"] in adaptive_grasp.STRAIGHT_DOWN
            if straight and abs(float(template["grasp"]["pitch"]) + 90.0) > 1e-6:
                continue      # remembered tilted grasp: not allowed for this object
            for angle in self.memory.rotation_options(dims, template, center, yaw):
                pose = self.memory.moved_grasp(template, center, angle)
                with self.grasp_limits():
                    grasp = planner.solve_pose(pose["target"], pose["q_warm"],
                                               pose["direction"], pose["jaw_axis"])
                if grasp is None:
                    continue
                q_grasp = grasp["q"]
                if (straight and adaptive_grasp.STRAIGHT_DOWN_ROLL is not None
                        and abs(adaptive_grasp.wrap_half_turn(q_grasp[4] - adaptive_grasp.STRAIGHT_DOWN_ROLL))
                        > adaptive_grasp.STRAIGHT_DOWN_ROLL_TOL):
                    continue  # wrist would be twisted
                T = grasp_transform(q_grasp)
                direction, jaw = T[:3, 2], T[:3, 0]
                target_actual = grasp_position(q_grasp)
                approach_point = target_actual + pose["approach_offset"]
                lift_point = target_actual + pose["lift_offset"]
                approach = planner.solve_pose(approach_point, q_grasp, direction, jaw)
                lift = planner.solve_pose(lift_point, q_grasp, direction, jaw)
                if approach is None or lift is None:
                    continue
                out.append({
                    "name": template["object"],
                    "score": -r["score"],
                    "pitch": template["grasp"]["pitch"],
                    "yaw_offset": template["grasp"]["yaw_offset"],
                    "target": target_actual,
                    "direction": direction,
                    "jaw_axis": jaw,
                    "approach": approach_point,
                    "lift": lift_point,
                    "approach_distance": float(np.linalg.norm(pose["approach_offset"])),
                    "lift_distance": float(np.linalg.norm(pose["lift_offset"])),
                    "q_approach": approach["q"],
                    "q_grasp": q_grasp,
                    "q_lift": lift["q"],
                    "position_error": grasp["error"],
                    "learned_from": template["id"],
                    "learned_rank": rank,
                    "learned_turn_deg": float(np.degrees(angle)),
                })
        print(f"[learn] {len(out)} predicted grasp(s) solved by inverse kinematics", flush=True)
        return out

    def attempt(self, target, placements, real_arm, view, candidates, failed,
                learned=None, delivery_source=None):
        """One simulated pick-and-place in a freshly built scene.
        learned: (ranked recipes, object centre, yaw, dims) to try the plan
        memory's predicted grasps instead of the grasp search."""
        robot = DelilahSimulator(view=view, placements=placements)

        try:
            # Sanity check: our base->world shift matches the simulator.
            if np.linalg.norm(robot.base_to_world([0, 0, 0])
                              - [0, 0, self.base_height]) > 1e-3:
                raise RuntimeError("Simulator base frame is not where fetch expects it")

            controller = LearnedPickAndPlace(robot, robot.environment,
                                             delivery_source=delivery_source)
            prelude = None
            start = np.append(self.config["twin"]["ready_pose_deg"], 100.0)
            controller.home = np.radians(start[:5])   # end where the plan starts

            if real_arm is not None:
                real_arm = np.asarray(real_arm, dtype=float)
                robot.set_arm(real_arm)
                q_real = np.radians(real_arm[:5])

                margin = np.radians(0.5)   # limits are already narrowed by the safety margin
                inside_limits = np.all(
                    (q_real >= JOINT_LIMITS[:, 0] + margin)
                    & (q_real <= JOINT_LIMITS[:, 1] - margin)
                )
                if inside_limits and controller.checker.configuration_safe(
                    q_real, gripper=real_arm[5]
                ):
                    start = real_arm.copy()
                    if self.config["twin"]["return_to_start_pose"]:
                        controller.home = q_real.copy()
                else:
                    # The real pose touches something in the model (often the
                    # folded rest pose). Start the plan from the ready pose.
                    ready = np.append(self.config["twin"]["ready_pose_deg"], real_arm[5])
                    prelude = ready
                    start = ready
                    controller.home = np.radians(ready[:5])
                    print("[twin] real arm pose is not collision-free in the model; "
                          f"the arm will first move to the ready pose {ready[:5]}", flush=True)

            robot.set_arm(start)
            robot.settle(0.5)

            # Reuse grasp candidates between attempts and skip ones that failed.
            generate = controller.grasp_planner.generate_candidates

            def remaining_candidates(name, config):
                if "all" not in candidates:
                    # Only the grasp pose must be inside the calibrated ranges;
                    # approach, lift and every path use the full joint range.
                    # (The adaptive search checks its grasp poses itself:
                    # adaptive_grasp.GRASP_JOINT_RANGES.)
                    if learned is not None:
                        found = self.learned_candidates(controller, *learned)
                    else:
                        found = generate(name, config)
                    # Every grasp source (search, tissue box planner, memory) must
                    # put the grasp inside the calibrated joint ranges.
                    candidates["all"] = [c for c in found if self.grasp_in_range(c)]
                    if len(candidates["all"]) < len(found):
                        print(f"[twin] {len(found) - len(candidates['all'])} grasp(s) dropped: "
                              "grasp pose outside the calibrated wrist range", flush=True)
                return [c for c in candidates["all"]
                        if self.candidate_key(c) not in failed]

            controller.grasp_planner.generate_candidates = remaining_candidates

            # The tissue box planner solves grasp poses directly: let it solve
            # them inside the calibrated ranges (scope "grasp").
            nominal = controller.grasp_planner.generate_nominal_candidates

            def nominal_in_range(*args, **kwargs):
                with self.grasp_limits():
                    return nominal(*args, **kwargs)

            controller.grasp_planner.generate_nominal_candidates = nominal_in_range

            commands = []
            original_step = robot.step

            def recording_step(n=1, realtime=None):
                for _ in range(n):
                    original_step(1, realtime)
                    commands.append(robot.sim.get_command()["arm"].copy())

            robot.step = recording_step

            try:
                ok = controller.execute(target, self.objects[target])
            except ValueError as error:
                # e.g. a trajectory starting outside the joint limits: treat it
                # as a failed attempt (next grasp) instead of killing the node.
                print(f"[twin] simulation error: {error}", flush=True)
                ok = False
            robot.step = original_step

            if not ok:
                if controller.selected_grasp is None:
                    return TwinPlan(False, None, start, prelude, "no candidates left")
                failed.add(self.candidate_key(controller.selected_grasp))
                return TwinPlan(False, None, start, prelude, "attempt failed",
                                grasp=controller.selected_grasp,
                                delivery=controller.selected_delivery)

            if view:
                print("[twin] Close the viewer to continue.", flush=True)
                while robot.sim.viewer_is_open():
                    robot.step(realtime=True)

            return TwinPlan(True, np.asarray(commands), start, prelude,
                            f"plan ready: {len(commands)} sim steps",
                            grasp=controller.selected_grasp,
                            delivery=controller.selected_delivery)

        finally:
            robot.close()
