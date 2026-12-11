"""Plan memory: a small learning model for the digital twin.

Every pick-and-place the twin simulates (and every real execution) is stored
as one example:

    features  object name, object centre x, y (arm-base frame, m), object yaw
    recipe    the grasp that was used, described relative to the object
              (approach pitch, jaw direction relative to the object, grasp height)
    reward    +1.0  simulation passed          -1.0  simulation failed
              +1.5  real arm delivered it      -2.0  real gripper closed on nothing
              -1.0  real fetch aborted
    template  for successes: the verified joint poses (approach, grasp, lift)
              and the verified tray delivery (above-tray pose, release pose,
              lowering path)

The model is a kernel-weighted nearest-neighbour estimator (Nadaraya-Watson
regression). For a new request it estimates, for each recipe seen before for
that object, the expected reward at the new position:

    w_i   = exp(-0.5 * (|xy - xy_i|^2 / s_pos^2 + angle(yaw - yaw_i)^2 / s_yaw^2))
    score = sum_i(w_i * reward_i) / (sum_i(w_i) + shrinkage)

Close examples count most. Failures near the new position push a recipe down,
and an example far away barely counts (the shrinkage term keeps its score near
zero). The best recipes, each with its nearest verified template, are handed to
the digital twin. The twin moves the template's grasp pose with the object
and re-solves the inverse kinematics from the template's joint angles, so it
reuses the last optimal path at the old position and adapts it to a new one.
The simulation still verifies every plan before the real arm moves. If the
predicted grasps fail, the twin falls back to the full grasp search, and that
result is learned too.

The memory is a JSON file (memory/plan_memory.json). Delete it to start over.
"""

import fcntl
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from kinematics.forward_kinematics import grasp_position, grasp_transform


ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT / "memory" / "plan_memory.json"
VERSION = 1
MAX_ENTRIES = 3000

REWARDS = {
    "sim_success": 1.0,
    "sim_failure": -1.0,
    "real_done": 1.5,
    "real_grasp_missed": -2.0,
    "real_failed": -1.0,
}


def _wrap(angle):
    """Angle wrapped to (-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _list(value):
    # Full precision: plans often sit exactly on a (narrowed) joint limit, and
    # rounding could push a remembered pose a hair outside it.
    return np.asarray(value, dtype=float).tolist()


class PlanMemory:

    def __init__(self, config=None, path=None):
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.path = Path(path or config.get("memory_file") or DEFAULT_PATH)
        if not self.path.is_absolute():
            self.path = ROOT / self.path
        self.sigma_pos = float(config.get("position_scale_m", 0.04))
        self.sigma_yaw = math.radians(float(config.get("yaw_scale_deg", 35.0)))
        self.shrinkage = float(config.get("shrinkage", 0.3))
        self.min_score = float(config.get("min_score", 0.05))
        self.top_k = int(config.get("top_recipes", 3))

    # ------------------------------------------------------------------
    # Storage (shared safely between the fetch node and the trainer)
    # ------------------------------------------------------------------

    def _lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path.with_name(self.path.name + ".lock"), "w")
        fcntl.flock(handle, fcntl.LOCK_EX)
        return handle

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as error:
            print(f"[learn] memory unreadable ({error}); starting empty", flush=True)
            return []
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return []
        entries = data.get("entries")
        return entries if isinstance(entries, list) else []

    def entries(self):
        return self._read()

    def _append(self, entry):
        handle = self._lock()
        try:
            entries = self._read()
            entries.append(entry)
            entries = entries[-MAX_ENTRIES:]
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent,
                                             prefix=self.path.name + ".", suffix=".tmp",
                                             delete=False) as f:
                json.dump({"version": VERSION, "entries": entries}, f, allow_nan=False)
                f.write("\n")
                temporary = f.name
            os.replace(temporary, self.path)
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()

    # ------------------------------------------------------------------
    # Features and recipes
    # ------------------------------------------------------------------

    @staticmethod
    def is_round(dims):
        return abs(dims[0] - dims[1]) < 0.01

    def reference_angle(self, dims, x, y, yaw):
        """Frame the recipe is described in: the object's own yaw for boxes,
        the line from the robot to the object for round items."""
        return math.atan2(y, x) if self.is_round(dims) else yaw

    def recipe_key(self, dims, x, y, yaw, q_grasp):
        T = grasp_transform(np.asarray(q_grasp, dtype=float))
        direction, jaw = T[:3, 2], T[:3, 0]
        pitch = math.degrees(math.asin(float(np.clip(direction[2], -1.0, 1.0))))
        ref = self.reference_angle(dims, x, y, yaw)
        jaw_rel = math.degrees(_wrap(math.atan2(jaw[1], jaw[0]) - ref)) % 180.0
        height_mm = float(T[2, 3]) * 1000.0
        return (f"pitch{15 * round(pitch / 15):+d}_jaw{(15 * round(jaw_rel / 15)) % 180:d}"
                f"_z{5 * round(height_mm / 5):+d}mm")

    def kernel(self, dims, query, entry):
        dx = query[0] - entry["x"]
        dy = query[1] - entry["y"]
        d2 = (dx * dx + dy * dy) / self.sigma_pos ** 2
        if not self.is_round(dims):
            # boxes look the same turned by 180 deg
            dyaw = (query[2] - entry["yaw"] + math.pi / 2) % math.pi - math.pi / 2
            d2 += (dyaw / self.sigma_yaw) ** 2
        return math.exp(-0.5 * d2)

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def record(self, name, dims, center, yaw, grasp, delivery, outcome, note=""):
        """Store one example. grasp: the candidate dict the twin used (or None)."""
        if not self.enabled or grasp is None:
            return None
        x, y = float(center[0]), float(center[1])
        yaw = float(yaw)
        q = {k: np.asarray(grasp[k], dtype=float) for k in ("q_approach", "q_grasp", "q_lift")}
        entry = {
            "id": f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{int(time.monotonic() * 1000) % 100000}",
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "object": name,
            "dims": _list(dims),
            "x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4),
            "recipe": self.recipe_key(dims, x, y, yaw, q["q_grasp"]),
            "outcome": outcome,
            "reward": REWARDS[outcome],
            "note": note,
        }
        if REWARDS[outcome] > 0:
            entry["grasp"] = {
                "q_approach": _list(q["q_approach"]),
                "q_grasp": _list(q["q_grasp"]),
                "q_lift": _list(q["q_lift"]),
                "pitch": float(grasp.get("pitch", 0.0)),
                "yaw_offset": float(grasp.get("yaw_offset", 0.0)) if not isinstance(
                    grasp.get("yaw_offset"), str) else 0.0,
            }
            if delivery is not None:
                entry["delivery"] = {
                    "q_above": _list(delivery["q_above"]),
                    "q_release": _list(delivery["q_release"]),
                    "lower": _list(delivery["lower"]["position"]),
                }
        self._append(entry)
        return entry

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def rank(self, name, dims, center, yaw):
        """Best recipes for this object at this pose:
        list of dicts {recipe, score, support, template, distance_m}."""
        if not self.enabled:
            return []
        query = (float(center[0]), float(center[1]), float(yaw))
        dims = list(dims)
        examples = [e for e in self._read()
                    if e.get("object") == name and np.allclose(e.get("dims", []), dims, atol=1e-4)]
        groups = {}
        for e in examples:
            groups.setdefault(e["recipe"], []).append(e)

        ranked = []
        for recipe, group in groups.items():
            weights = [self.kernel(dims, query, e) for e in group]
            total = sum(weights)
            score = sum(w * e["reward"] for w, e in zip(weights, group)) / (total + self.shrinkage)
            templates = [(w, e) for w, e in zip(weights, group) if "grasp" in e]
            if not templates or score < self.min_score:
                continue
            w, template = max(templates, key=lambda item: item[0])
            ranked.append({
                "recipe": recipe,
                "score": score,
                "support": total,
                "template": template,
                "distance_m": math.hypot(query[0] - template["x"], query[1] - template["y"]),
            })
        ranked.sort(key=lambda r: r["score"], reverse=True)
        return ranked[: self.top_k]

    def rotation_options(self, dims, template, center, yaw):
        """Angles (rad) to turn the template's grasp about the object centre so
        it fits the new pose. Boxes: follow the object's yaw (two ways, they
        are symmetric), closest to the robot-relative direction first. Round
        items: keep the grasp's angle relative to the robot."""
        radial = _wrap(math.atan2(center[1], center[0]) - math.atan2(template["y"], template["x"]))
        if self.is_round(dims):
            return [radial]
        turn = _wrap(yaw - template["yaw"])
        options = sorted([turn, _wrap(turn + math.pi)], key=lambda a: abs(_wrap(a - radial)))
        options.append(radial)
        unique = []
        for a in options:
            if all(abs(_wrap(a - b)) > math.radians(5) for b in unique):
                unique.append(a)
        return unique

    @staticmethod
    def moved_grasp(template, center, angle):
        """The template's grasp pose turned by `angle` about the old object
        centre and carried to the new centre (arm-base frame).
        Returns target, direction, jaw_axis, the approach and lift points as
        offsets from the grasp point (turned the same way), and warm-start
        joint angles for the inverse kinematics."""
        g = template["grasp"]
        q_grasp = np.asarray(g["q_grasp"], dtype=float)
        T = grasp_transform(q_grasp)
        old_target = T[:3, 3]
        old_center = np.array([template["x"], template["y"], 0.0])
        new_center = np.array([float(center[0]), float(center[1]), 0.0])
        R = _rot_z(angle)
        target = R @ (old_target - old_center) + new_center
        target[2] = old_target[2]                         # same height above the table
        pan_shift = (math.atan2(target[1], target[0])
                     - math.atan2(old_target[1], old_target[0]))
        warm = q_grasp.copy()
        warm[0] += pan_shift
        approach = grasp_position(np.asarray(g["q_approach"], dtype=float)) - old_target
        lift = grasp_position(np.asarray(g["q_lift"], dtype=float)) - old_target
        return {
            "target": target,
            "direction": R @ T[:3, 2],
            "jaw_axis": R @ T[:3, 0],
            "approach_offset": R @ approach,
            "lift_offset": R @ lift,
            "q_warm": warm,
        }

    def deliveries(self, name, dims, recipe=None, limit=3):
        """Verified tray deliveries for this object, same recipe first, newest first."""
        if not self.enabled:
            return []
        found = [e for e in reversed(self._read())
                 if e.get("object") == name and "delivery" in e
                 and np.allclose(e.get("dims", []), list(dims), atol=1e-4)]
        found.sort(key=lambda e: e["recipe"] != recipe)       # stable: keeps newest first
        out, seen = [], set()
        for e in found:
            key = tuple(np.round(e["delivery"]["q_release"], 3))
            if key in seen:
                continue
            seen.add(key)
            out.append(e["delivery"])
            if len(out) >= limit:
                break
        return out

    def summary(self, name=None):
        entries = self._read()
        if name:
            entries = [e for e in entries if e.get("object") == name]
        counts = {}
        for e in entries:
            c = counts.setdefault(e["object"], {"examples": 0, "successes": 0, "recipes": set()})
            c["examples"] += 1
            c["successes"] += e["reward"] > 0
            c["recipes"].add(e["recipe"])
        return {k: {**v, "recipes": len(v["recipes"])} for k, v in counts.items()}
