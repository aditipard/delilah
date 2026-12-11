import numpy as np
import mujoco

from control.collision_checker import CollisionChecker

from kinematics.forward_kinematics import (
    grasp_position,
    grasp_transform,
    fingertip_position,
    TCP_OFFSET
)



# Stop the search once this many complete candidates are found (best first by
# score). The digital twin lowers it (config/fetch.yaml twin.max_candidates).
MAX_CANDIDATES = 40

# Real-arm grasp tolerance (config/fetch.yaml twin.grasp_tolerance), set by the
# digital twin. None = the simulation's original behaviour (sub-millimetre
# accuracy assumed). The real arm lands ~10-12 mm from where the model says
# (calibration touches, leave-one-out), so for it the planner:
#   * leaves a wider gap between the FIXED jaw and the object (the moving jaw
#     sweeps the object into it, so the far side tolerates any error),
#   * puts the fingertips a set depth below the object's top (a short object
#     like the Reese's cup was grasped by its top 5 mm and missed),
#   * never plans the fingertips closer to the table than a safe margin.
# Keys: jaw_clearance_m (list, first = preferred), tip_above_table_m,
#       min_tip_above_table_m, min_jaw_overlap_m.
TOLERANCE = None

# Calibrated joint ranges (radians, shape (5, 2)) the GRASP pose must lie in,
# set by the digital twin when fetch.yaml twin.calibrated_range_scope is
# "grasp". None = no extra check (the ranges then narrow JOINT_LIMITS for
# the whole plan instead). Checked here so the candidate cap counts only
# grasps that can be used.
GRASP_JOINT_RANGES = None
# Objects grasped only straight down (pitch -90) with the wrist roll held at
# its untwisted value: set from fetch.yaml twin.straight_down_grasp and
# twin.straight_down_wrist_roll_deg (2026-12-10). STRAIGHT_DOWN_ROLL is in
# model radians; None = keep the jaws at yaw offset 0.
STRAIGHT_DOWN = set()
STRAIGHT_DOWN_ROLL = None
STRAIGHT_DOWN_ROLL_TOL = np.radians(12.0)


def wrap_half_turn(a):
    """Angle wrapped to [-90, 90) deg: the jaws flipped 180 deg are the same grasp."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def grasp_in_calibrated_range(q):
    if GRASP_JOINT_RANGES is None:
        return True
    q = np.asarray(q, dtype=float)
    return bool(np.all((q >= GRASP_JOINT_RANGES[:, 0]) & (q <= GRASP_JOINT_RANGES[:, 1])))

class AdaptiveGraspPlanner:

    def __init__(self, planner):

        self.planner = planner
        self.robot = planner.robot

        self.checker = CollisionChecker(
            support_z=planner.surface_z,
            robot=self.robot
        )

        self.pad_id = mujoco.mj_name2id(
            self.robot.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "Wrist_Roll_08c-v1_pad"
        )

        if self.pad_id < 0:
            raise RuntimeError("Fixed jaw pad not found")

        self.pad_size = self.robot.model.geom_size[
            self.pad_id
        ].copy()

    def safe(self, q, name):

        return self.checker.configuration_safe(
            q,
            gripper=100,
            target=name,
            allow_target_contact=True
        )

    def fixed_pad_pose(self, q):

        self.checker.sync_state()
        self.checker.set_configuration(q, 100)

        data = self.checker.data

        position = data.geom_xpos[
            self.pad_id
        ].copy()

        rotation = data.geom_xmat[
            self.pad_id
        ].reshape(3, 3).copy()

        return position, rotation

    def object_radius(self, name, axis):

        state = self.robot.object_state(name)

        dimensions = np.asarray(
            self.robot.objects[name]["dimensions"]
        )

        axis = np.asarray(axis, dtype=float)
        axis /= np.linalg.norm(axis)

        axis_world = (
            self.robot.base_to_world(axis)
            - self.robot.base_to_world([0, 0, 0])
        )

        local_axis = state["rotation"].T @ axis_world

        return float(
            np.sum(
                np.abs(local_axis) * dimensions / 2
            )
        )

    def corrected_target(
        self,
        name,
        center,
        q,
        clearance
    ):

        T = grasp_transform(q)

        tcp = T[:3, 3]
        jaw = T[:3, 0]

        pad_world, pad_rotation = (
            self.fixed_pad_pose(q)
        )

        pad_base = self.robot.world_to_base(
            pad_world
        )

        jaw_world = (
            self.robot.base_to_world(jaw)
            - self.robot.base_to_world([0, 0, 0])
        )

        pad_radius = np.sum(
            np.abs(pad_rotation.T @ jaw_world)
            * self.pad_size
        )

        pad_offset = np.dot(
            pad_base - tcp, jaw
        )

        side = -1.0 if pad_offset < 0 else 1.0

        toward_object = -side * jaw

        pad_distance = (
            abs(pad_offset) - pad_radius
        )

        object_radius = self.object_radius(
            name, jaw
        )

        shift = (
            object_radius
            + clearance
            - pad_distance
        )

        corrected = (
            center
            - shift * toward_object
        )

        return corrected

    def jaw_clearances(self):

        if TOLERANCE is not None:
            return list(TOLERANCE["jaw_clearance_m"])

        return [0.002, 0.005, 0.008]

    def clearance_cost(self, clearance):

        if TOLERANCE is not None:
            # prefer the configured gap, not the smallest one
            preferred = TOLERANCE["jaw_clearance_m"][0]
            return abs(clearance - preferred) * 20

        return clearance * 20

    def object_top_z(self, name):
        """Highest point of the object's box, in the base frame."""

        state = self.robot.object_state(name)
        half = np.asarray(
            self.robot.objects[name]["dimensions"], dtype=float
        ) / 2

        corners = [
            state["position"]
            + state["rotation"] @ (half * (2 * np.array(index) - 1))
            for index in np.ndindex(2, 2, 2)
        ]

        return max(
            self.robot.world_to_base(c)[2] for c in corners
        )

    def tolerant_heights(self, name, nominal):
        """Height offsets that put the fingertips tip_above_table_m above the
        table for a top-down grasp, when the nominal grasp point is so low
        that the fingers would otherwise stop on the table (Reese's cup)."""

        if TOLERANCE is None:
            return None

        # Fingertips sit -TCP_OFFSET[2] further along the finger than the grasp
        # point: for a top-down grasp that is how far below it they reach.
        reach = -TCP_OFFSET[2]
        tcp_z = (
            self.planner.surface_z
            + TOLERANCE["tip_above_table_m"]
            + reach
        )
        floor = tcp_z - nominal[2]

        if floor <= 0:
            return None      # tall object: nominal grasp is far above the table

        return [floor, floor + 0.004, floor - 0.003, floor + 0.008]

    def depth_offsets(self, low_object):
        """Pushes of the grasp point along the finger direction. For a low
        object on the real arm, the fingertip window above the table is only a
        few millimetres wide (and how far the tips reach below the grasp point
        depends on the wrist tilt), so search it in fine steps."""

        if TOLERANCE is not None and low_object:
            return [0.0, 0.003, 0.006, -0.003]

        return [0.0, -0.010, 0.010]

    def tolerant_enough(self, name, q, top_z):
        """Real-arm filter: fingertips deep enough on the object, clear of the table."""

        if TOLERANCE is None:
            return True

        lowest = min(
            fingertip_position(q)[2],
            grasp_position(q)[2]
        )

        above_table = lowest - self.planner.surface_z
        overlap = top_z - lowest

        return (
            above_table >= TOLERANCE["min_tip_above_table_m"]
            and overlap >= TOLERANCE["min_jaw_overlap_m"]
        )

    def height_offsets(self, name):

        if name == "reeses":
            return [0.0, 0.003, 0.006, 0.010]

        return [
            0.0,
            0.010,
            -0.010,
            0.020,
            -0.020
        ]

    def pitch_options(self, name):

        if name in STRAIGHT_DOWN:
            return [-90]

        if name == "reeses":
            return [
                -30, -45, -60,
                -75, -90,
                -20, -10, 0
            ]

        return [
            -75, -60, -90,
            -45, -30, -15, 0
        ]

    def yaw_options(self, name):

        if name in STRAIGHT_DOWN:
            return getattr(self, "straight_yaws", None) or [0]

        if name == "reeses":
            return [
                0, -15, 15,
                -30, 30,
                -45, 45,
                -60, 60,
                -90, 90
            ]

        return [
            0, -15, 15,
            -30, 30,
            -45, 45,
            -60, 60
        ]

    def solve(
        self,
        target,
        q_initial,
        direction,
        jaw
    ):

        return self.planner.solve_pose(
            target,
            q_initial,
            direction.copy(),
            jaw.copy()
        )

    def approach_options(
        self,
        name,
        target,
        q_grasp,
        direction,
        jaw
    ):

        options = []

        for distance in [
            0.09, 0.07, 0.05, 0.03
        ]:

            position = (
                target - distance * direction
            )

            result = self.solve(
                position,
                q_grasp,
                direction,
                jaw
            )

            if result is None:
                continue

            q = result["q"]

            if not self.safe(q, name):
                continue

            cost = (
                self.planner.joint_limit_penalty(q)
                + 0.5 * np.linalg.norm(q - q_grasp)
                + abs(0.07 - distance) * 10
            )

            options.append({
                "q": q,
                "position": position,
                "distance": distance,
                "cost": cost
            })

        return sorted(
            options,
            key=lambda option: option["cost"]
        )

    def lift_options(
        self,
        name,
        target,
        q_grasp,
        direction,
        jaw
    ):

        options = []

        for distance in [0.08, 0.07, 0.06]:

            position = target + np.array([
                0.0, 0.0, distance
            ])

            result = self.solve(
                position,
                q_grasp,
                direction,
                jaw
            )

            if result is None:
                continue

            q = result["q"]

            cost = (
                self.planner.joint_limit_penalty(q)
                + 0.5 * np.linalg.norm(q - q_grasp)
                + 2 * (1 - distance / 0.08)
            )

            options.append({
                "q": q,
                "position": position,
                "distance": distance,
                "cost": cost
            })

        return sorted(
            options,
            key=lambda option: option["cost"]
        )

    def straight_down_yaws(self, nominal, q_initial, radial_yaw):
        """Yaw offsets (deg) for a vertical grasp whose wrist roll is the
        untwisted STRAIGHT_DOWN_ROLL. Pointing straight down, turning the jaws
        about the vertical only turns the wrist roll, so two solves give the
        offset that puts the roll there; that offset and +-5 deg are searched."""
        if STRAIGHT_DOWN_ROLL is None:
            return [0]
        down = np.array([0.0, 0.0, -1.0])
        above = nominal + np.array([0.0, 0.0, 0.03])   # the roll does not depend on height
        rolls = []
        for off in (0.0, 20.0):
            yaw = radial_yaw + np.radians(off)
            r = None
            for sign in (1, -1):
                r = self.solve(above, q_initial, down, sign * np.array([-np.sin(yaw), np.cos(yaw), 0.0]))
                if r is not None:
                    break
            if r is None:
                print("Straight-down grasp: no vertical pose found to set the jaw angle", flush=True)
                return [0]
            rolls.append(float(r["q"][4]))
        slope = wrap_half_turn(rolls[1] - rolls[0]) / np.radians(20.0)
        if abs(abs(slope) - 1.0) > 0.3:
            return [0]
        best = np.degrees(wrap_half_turn(np.sign(slope) * (STRAIGHT_DOWN_ROLL - rolls[0])))
        print(f"Straight-down grasp: jaw yaw offset {best:.0f} deg keeps the wrist roll untwisted",
              flush=True)
        return [round(best + d, 1) for d in (0.0, -5.0, 5.0)]

    def generate_candidates(self, name, config):

        nominal = self.planner.get_target(
            name, config
        )

        q_initial = self.robot.joint_angles()

        radial_yaw = np.arctan2(
            nominal[1], nominal[0]
        )

        self.straight_yaws = (self.straight_down_yaws(nominal, q_initial, radial_yaw)
                              if name in STRAIGHT_DOWN else None)

        candidates = []
        attempted = 0

        print(
            f"Adaptive grasp search: {name}",
            flush=True
        )

        top_z = self.object_top_z(name)
        low_heights = self.tolerant_heights(name, nominal)
        heights = low_heights or self.height_offsets(name)
        depths = self.depth_offsets(low_heights is not None)

        for height in heights:

            center = nominal + np.array([
                0.0, 0.0, height
            ])

            print(
                f"Searching height offset: "
                f"{height * 1000:.1f} mm",
                flush=True
            )

            for yaw_offset in self.yaw_options(name):

                yaw = (
                    radial_yaw
                    + np.radians(yaw_offset)
                )

                for pitch_deg in self.pitch_options(name):

                    pitch = np.radians(pitch_deg)

                    direction = np.array([
                        np.cos(pitch) * np.cos(yaw),
                        np.cos(pitch) * np.sin(yaw),
                        np.sin(pitch)
                    ])

                    jaw = np.array([
                        -np.sin(yaw),
                        np.cos(yaw),
                        0.0
                    ])

                    for sign in [1, -1]:

                        jaw_axis = sign * jaw

                        initial = self.solve(
                            center,
                            q_initial,
                            direction,
                            jaw_axis
                        )

                        if initial is None:
                            continue

                        q_reference = initial["q"]

                        for clearance in self.jaw_clearances():

                            corrected = self.corrected_target(
                                name,
                                center,
                                q_reference,
                                clearance
                            )

                            for depth in depths:

                                attempted += 1

                                target = (
                                    corrected
                                    + depth * direction
                                )

                                result = self.solve(
                                    target,
                                    q_reference,
                                    direction,
                                    jaw_axis
                                )

                                if result is None:
                                    continue

                                q_grasp = result["q"]

                                if not self.safe(
                                    q_grasp, name
                                ):
                                    continue

                                if not grasp_in_calibrated_range(q_grasp):
                                    continue

                                if (name in STRAIGHT_DOWN and STRAIGHT_DOWN_ROLL is not None
                                        and abs(wrap_half_turn(q_grasp[4] - STRAIGHT_DOWN_ROLL))
                                        > STRAIGHT_DOWN_ROLL_TOL):
                                    continue

                                if not self.tolerant_enough(
                                    name, q_grasp, top_z
                                ):
                                    continue

                                R = grasp_transform(
                                    q_grasp
                                )[:3, :3]

                                actual_direction = R[:, 2]
                                actual_jaw = R[:, 0]

                                target_actual = (
                                    grasp_position(q_grasp)
                                )

                                approaches = (
                                    self.approach_options(
                                        name,
                                        target_actual,
                                        q_grasp,
                                        actual_direction,
                                        actual_jaw
                                    )
                                )

                                if not approaches:
                                    continue

                                if not self.checker.gripper_motion_safe(
                                    q_grasp,
                                    start_percent=100,
                                    end_percent=0,
                                    target=name
                                ):
                                    continue

                                lifts = self.lift_options(
                                    name,
                                    target_actual,
                                    q_grasp,
                                    actual_direction,
                                    actual_jaw
                                )

                                if not lifts:
                                    continue

                                lift = lifts[0]

                                for approach in approaches:

                                    qa = approach["q"]
                                    ql = lift["q"]

                                    motion_cost = (
                                        np.linalg.norm(
                                            qa - q_initial
                                        )
                                        + np.linalg.norm(
                                            q_grasp - qa
                                        )
                                        + np.linalg.norm(
                                            ql - q_grasp
                                        )
                                    )

                                    margin = min(
                                        self.planner.joint_limit_margin(qa),
                                        self.planner.joint_limit_margin(q_grasp),
                                        self.planner.joint_limit_margin(ql)
                                    )

                                    score = (
                                        result["error"] * 1000
                                        + 0.1 * result["direction_error_deg"]
                                        + 0.1 * result["jaw_error_deg"]
                                        + 0.5 * motion_cost
                                        + approach["cost"]
                                        + lift["cost"]
                                        + abs(height - heights[0]) * 30
                                        + abs(depth) * 30
                                        + self.clearance_cost(clearance)
                                        + max(0, 5 - margin)
                                    )

                                    candidates.append({
                                        "name": name,
                                        "score": score,
                                        "pitch": pitch_deg,
                                        "yaw_offset": yaw_offset,
                                        "jaw_sign": sign,
                                        "target": target_actual,
                                        "direction": actual_direction,
                                        "jaw_axis": actual_jaw,
                                        "approach": approach["position"],
                                        "lift": lift["position"],
                                        "approach_distance": approach["distance"],
                                        "lift_distance": lift["distance"],
                                        "q_approach": qa,
                                        "q_grasp": q_grasp,
                                        "q_lift": ql,
                                        "position_error": result["error"],
                                        "direction_error": result["direction_error_deg"],
                                        "jaw_error": result["jaw_error_deg"],
                                        "clearance": self.planner.clearance(q_grasp),
                                        "joint_limit_margin_deg": margin,
                                        "height_offset": height,
                                        "depth_offset": depth,
                                        "jaw_clearance": clearance
                                    })

                                print(
                                    f"Screened candidates: "
                                    f"{len(candidates)}",
                                    flush=True
                                )

                                if len(candidates) >= MAX_CANDIDATES:

                                    candidates.sort(
                                        key=lambda c: c["score"]
                                    )

                                    print(
                                        "Adaptive attempts:",
                                        attempted
                                    )

                                    return candidates

        candidates.sort(
            key=lambda c: c["score"]
        )

        print("Adaptive attempts:", attempted)
        print("Screened candidates:", len(candidates))

        return candidates
