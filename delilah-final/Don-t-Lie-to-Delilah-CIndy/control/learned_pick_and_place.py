"""PickAndPlace that reuses deliveries the plan memory learned.

The tray never moves, so a release pose that put this object safely in the
tray before usually works again. The original controller only reuses a saved
delivery when the arm is within 2 deg of where it started last time, which
never happens with a real, moved object. Here each remembered delivery is
checked against the current grasp:

  * the object, held as it is now, must sit inside the tray at the remembered
    release pose, 5-55 mm above the bottom (the same limits execute() checks);
  * the remembered lowering path must be collision-free with this object;
  * a new transport path from where the arm is now to the above-tray pose is
    planned (one joint-space path, fast).

Only if no remembered delivery passes does the full delivery search run
(the slow part: up to 13 x 5 x 3 x 3 inverse-kinematics solves).
"""

import numpy as np

from .pick_and_place import PickAndPlace


class LearnedPickAndPlace(PickAndPlace):

    def __init__(self, robot, environment, delivery_source=None):
        """delivery_source(selected_grasp) -> remembered deliveries, best first."""
        # A non-None preferred delivery makes execute() call checked_cached_delivery.
        super().__init__(robot, environment,
                         preferred_plan={"delivery": "learned"} if delivery_source else None)
        self.delivery_source = delivery_source
        self.used_learned_delivery = False

    def checked_cached_delivery(self, name, delivery, cached_plan):
        tray = self.environment["tray"]
        tray_bottom = (self.environment["simulation"]["support_z_world"]
                       + tray["bottom_thickness"])

        remembered = self.delivery_source(self.selected_grasp) if self.delivery_source else []
        if not remembered:
            print("[learn] no remembered delivery for this object yet; "
                  "running the full delivery search", flush=True)
            return None

        for index, stored in enumerate(remembered, 1):
            try:
                q_above = np.asarray(stored["q_above"], dtype=float)
                q_release = np.asarray(stored["q_release"], dtype=float)
                lower = np.asarray(stored["lower"], dtype=float)
            except (KeyError, TypeError, ValueError):
                continue
            if (q_above.shape != (5,) or q_release.shape != (5,) or lower.ndim != 2
                    or lower.shape[1] != 5 or len(lower) < 2):
                continue

            position, rotation = delivery.object_pose(q_release)
            corners = delivery.carried.corners(position, rotation)
            gap = float(np.min(corners[:, 2]) - tray_bottom)
            if not delivery.inside_tray(corners) or not 0.005 <= gap <= 0.055:
                print(f"[learn] remembered delivery {index}: object would not sit in the tray "
                      f"(gap {gap * 1000:.0f} mm); next", flush=True)
                continue

            if not delivery.checker.trajectory_safe(
                {"position": lower}, gripper=delivery.gripper,
                target=name, allow_target_contact=True
            ):
                print(f"[learn] remembered delivery {index}: lowering path collides "
                      f"({delivery.checker.last_collision}); next", flush=True)
                continue

            transport = delivery.plan_transport(self.robot.joint_angles(), q_above)
            if transport is None:
                print(f"[learn] remembered delivery {index}: no transport path; next",
                      flush=True)
                continue

            print(f"[learn] reusing remembered delivery {index} "
                  f"(release gap {gap * 1000:.0f} mm)", flush=True)
            self.used_learned_delivery = True
            return {
                "transport": transport,
                "lower": {"position": lower},
                "q_above": q_above,
                "q_release": q_release,
            }

        print("[learn] no remembered delivery fits; running the full delivery search",
              flush=True)
        return None
