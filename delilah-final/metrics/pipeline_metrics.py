"""Delilah pipeline metrics, recomputed from the raw logs.

Reads every run in /home/team5/Delilah_Project/logs (fetch.log, speech.log), the
YOLO validation results (out/yolo_val.jsonl, from yolo_val.py) and the ArUco
calibration touches, and writes one JSON file per dashboard dataset to out/,
each {"rows": [...], "meta": [...]}. Run with the vision env (needs numpy, yaml):
  ~/miniconda3/envs/vision/bin/python pipeline_metrics.py
"""
import collections
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
LOGS = "/home/team5/Delilah_Project/logs"
ARM = "/home/team5/delilah-final/Don-t-Lie-to-Delilah-CIndy"
CODE = open(os.path.abspath(__file__)).read()
OBJECTS = ["tissues", "dino", "sunflower", "reeses"]
NUM = r"([-+]?\d+(?:\.\d+)?)"


def r1(v, n=1):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def pct(a, b):
    return r1(100.0 * a / b) if b else None


def write(name, rows, inputs):
    meta = [{"label": "pipeline_metrics.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs},
            {"label": "Computed", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    json.dump({"rows": rows, "meta": meta}, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


# ---------------------------------------------------------------- fetch logs
def stamp(line):
    m = re.search(r"\[(?:INFO|ERROR|WARN)\] \[(\d+\.\d+)\]", line)
    return float(m.group(1)) if m else None


def parse_fetch():
    attempts, runs = [], []
    for run in sorted(os.listdir(LOGS)):
        path = os.path.join(LOGS, run, "fetch.log")
        if not os.path.exists(path):
            continue
        runs.append(run)
        mode, cur = None, None
        for line in open(path, errors="replace"):
            line = line.rstrip("\n")
            t = stamp(line)
            if "Mode:" in line:
                mode = "EXECUTE" if "EXECUTE" in line else "PROBE" if "PROBE" in line else "PLAN"
            m = re.search(r"STATUS busy:(\w+)", line)
            if m:
                cur = {"run": run, "day": run[:8], "mode": mode, "object": m.group(1), "t0": t,
                       "waypoint_err": [], "probe": None, "probe_joints": None, "grip_pct": None,
                       "obstacles": {}}
                attempts.append(cur)
                continue
            if cur is None:
                continue
            m = re.search(r"(\w+) seen at x=" + NUM + r" y=" + NUM, line)
            if m:
                cur.update(t_seen=t, x=float(m.group(2)), y=float(m.group(3)))
            m = re.search(r"\[twin\] obstacle (\w+) at \[\s*([-\d.]+)\s+([-\d.]+)\s*\](.*)", line)
            if m and "nudged" not in m.group(4) and m.group(1) not in cur["obstacles"]:
                cur["obstacles"][m.group(1)] = (float(m.group(2)), float(m.group(3)))
            m = re.search(r"Twin: (.*) \((\d+\.\d+) s\)$", line)
            if m:
                cur.update(plan_s=float(m.group(2)), t_plan=t, plan_ok=m.group(1).startswith("plan ready"))
            m = re.search(r"\[arm\] executing (\d+) moves, ~(\d+) s", line)
            if m:
                cur["est_motion_s"] = float(m.group(2))
            m = re.search(r"\[probe\] gripper vs plan \(mm\): forward " + NUM + r", left " + NUM
                          + r", up " + NUM + r"\s+\(total " + NUM, line)
            if m:
                cur["probe"] = [float(m.group(i)) for i in (1, 2, 3, 4)]
            m = re.search(r"\[probe\] joints planned \[([^\]]*)\]\s+measured \[([^\]]*)\]", line)
            if m:
                cur["probe_joints"] = [[float(v) for v in g.split()] for g in m.groups()]
            m = re.search(r"joint errors \[([^\]]*)\]", line)
            if m:
                cur["waypoint_err"].append([float(v) for v in m.group(1).split()])
            m = re.search(r"\[grip\] object held at " + NUM, line)
            if m:
                cur["grip_pct"] = float(m.group(1))
            m = re.search(r"STATUS ((?:done|failed|probed|planned)\S*)", line)
            if m:
                parts = m.group(1).split(":")
                cur.update(status=m.group(1), t_end=t, outcome=parts[0],
                           reason=parts[2] if len(parts) > 2 else "")
                cur = None
    return runs, attempts


runs, attempts = parse_fetch()
FETCH_IN = f"{len(runs)} runs in {LOGS}/*/fetch.log ({runs[0]} to {runs[-1]})"
E = [a for a in attempts if a["mode"] == "EXECUTE" and "status" in a]   # real-arm tries with a result
interrupted = sum(1 for a in attempts if "status" not in a)
planned = [a for a in E if a.get("plan_ok")]
executed = [a for a in planned if a["reason"] != "arm"]                 # ran to the grasp
done = [a for a in E if a["outcome"] == "done"]


def funnel(rows):
    seen = [a for a in rows if a["reason"] != "not_seen"]
    pl = [a for a in seen if a.get("plan_ok")]
    ex = [a for a in pl if a["reason"] != "arm"]
    dn = [a for a in rows if a["outcome"] == "done"]
    return len(rows), len(seen), len(pl), len(ex), len(dn)


# Funnel
n, s, p, x, d = funnel(E)
write("funnel", [
    {"stage": "Fetch requested", "count": n, "pct_of_requests": 100.0, "pct_of_previous": None},
    {"stage": "Object detected", "count": s, "pct_of_requests": pct(s, n), "pct_of_previous": pct(s, n)},
    {"stage": "Safe plan found", "count": p, "pct_of_requests": pct(p, n), "pct_of_previous": pct(p, s)},
    {"stage": "Arm reached grasp", "count": x, "pct_of_requests": pct(x, n), "pct_of_previous": pct(x, p)},
    {"stage": "Delivered", "count": d, "pct_of_requests": pct(d, n), "pct_of_previous": pct(d, x)},
], FETCH_IN + "; real-arm (EXECUTE) tries with a final status")

# Outcomes
kinds = {"done": "Success", "not_seen": "Not detected", "too_far": "Refused before moving",
         "too_close": "Refused before moving", "no_safe_plan": "Refused before moving",
         "grasp_missed": "Failed after moving", "arm": "Failed after moving"}
labels = {"done": "Delivered", "not_seen": "Not detected", "too_far": "Refused: too far",
          "too_close": "Refused: neighbour too close", "no_safe_plan": "Refused: no safe plan",
          "grasp_missed": "Grasp missed", "arm": "Safety stop (stall/collision)"}
cnt = collections.Counter(a["reason"] or a["outcome"] for a in E)
write("outcomes", [{"outcome": labels[k], "kind": kinds[k], "count": v, "pct": pct(v, len(E))}
                   for k, v in cnt.most_common()], FETCH_IN)

# Per object
rows = []
for o in OBJECTS:
    g = [a for a in E if a["object"] == o]
    n, s, p, x, d = funnel(g)
    grips = [a["grip_pct"] for a in g if a["grip_pct"] is not None]
    rows.append({"object": o, "requests": n, "detected_pct": pct(s, n), "plan_found_pct": pct(p, s),
                 "grasp_success_pct": pct(d, x), "delivered": d, "end_to_end_pct": pct(d, n),
                 "grip_closed_pct": r1(np.mean(grips)) if grips else None})
write("objects", rows, FETCH_IN)

# Per day
rows = []
for day in sorted({a["day"] for a in E}):
    g = [a for a in E if a["day"] == day]
    n, s, p, x, d = funnel(g)
    pt = [a["plan_s"] for a in g if a.get("plan_ok")]
    et = [a["t_end"] - a["t_plan"] for a in g if a["outcome"] == "done"]
    rows.append({"day": f"{day[:4]}-{day[4:6]}-{day[6:]}", "requests": n, "delivered": d,
                 "end_to_end_pct": pct(d, n), "grasp_success_pct": pct(d, x),
                 "median_plan_s": r1(np.median(pt)) if pt else None,
                 "median_exec_s": r1(np.median(et)) if et else None})
write("days", rows, FETCH_IN)

# Grasp success by distance (x = metres in front of the arm base, camera estimate)
bins = [(0.20, 0.26, "20–26 cm"), (0.26, 0.30, "26–30 cm"), (0.30, 0.34, "30–34 cm")]
rows = []
for o in ["all"] + OBJECTS:
    for lo, hi, lab in bins:
        g = [a for a in executed if (o == "all" or a["object"] == o) and lo <= a["x"] < hi]
        dd = sum(a["outcome"] == "done" for a in g)
        rows.append({"object": o, "distance": lab, "tries": len(g), "delivered": dd,
                     "success_pct": pct(dd, len(g))})
write("distance", rows, FETCH_IN + "; tries where the arm reached the grasp, by the camera's x")

# Trend: executed grasps in time order, blocks of 17
ex_sorted = sorted(executed, key=lambda a: a["t0"])
rows = []
for i in range(0, len(ex_sorted), 17):
    g = ex_sorted[i:i + 17]
    dd = sum(a["outcome"] == "done" for a in g)
    f = datetime.fromtimestamp(g[0]["t0"]).strftime("%b %d %H:%M")    # robot's local time
    t = datetime.fromtimestamp(g[-1]["t0"]).strftime("%b %d %H:%M")
    rows.append({"block": f"Tries {i + 1}–{i + len(g)}", "from": f, "to": t, "tries": len(g),
                 "delivered": dd, "success_pct": pct(dd, len(g))})
write("trend", rows, FETCH_IN + "; tries where the arm reached the grasp, in time order")

# Arm accuracy: gripper position vs plan at the grasp pose (forward kinematics of measured joints)
P = np.array([a["probe"] for a in attempts if a["probe"]])
rows = []
for i, axis in enumerate(["Forward", "Left", "Up"]):
    rows.append({"axis": axis, "bias_mm": r1(P[:, i].mean(), 2), "sd_mm": r1(P[:, i].std(ddof=1), 2),
                 "max_abs_mm": r1(np.abs(P[:, i]).max(), 0), "n": len(P)})
rows.append({"axis": "3D distance", "bias_mm": r1(P[:, 3].mean(), 2), "sd_mm": r1(P[:, 3].std(ddof=1), 2),
             "max_abs_mm": r1(P[:, 3].max(), 0), "n": len(P)})
write("arm_axes", rows, FETCH_IN + "; every [probe] gripper-vs-plan line (all modes)")
J = np.array([np.subtract(a["probe_joints"][1], a["probe_joints"][0]) for a in attempts if a["probe_joints"]])
W = np.array([w for a in attempts for w in a["waypoint_err"]])
names = ["Shoulder pan", "Shoulder lift", "Elbow", "Wrist flex", "Wrist roll"]
write("arm_joints", [{"joint": names[j], "grasp_mean_abs_deg": r1(np.abs(J[:, j]).mean(), 2),
                      "waypoint_mean_abs_deg": r1(np.abs(W[:, j]).mean(), 2),
                      "waypoint_p95_deg": r1(np.percentile(np.abs(W[:, j]), 95), 2),
                      "waypoint_max_deg": r1(np.abs(W[:, j]).max(), 1)} for j in range(5)],
      FETCH_IN + f"; {len(J)} grasp poses, {len(W)} waypoints")

# Vision repeatability: an item left in place gives several sightings in one run
seq = collections.defaultdict(list)
for a in attempts:
    for o, xy in a["obstacles"].items():
        seq[(a["run"], o)].append(xy)
dev = []
groups = 0
for pts in seq.values():
    clusters = [[pts[0]]]
    for q in pts[1:]:
        if np.linalg.norm(np.subtract(q, np.mean(clusters[-1], axis=0))) <= 0.02:
            clusters[-1].append(q)
        else:
            clusters.append([q])
    for c in clusters:
        if len(c) >= 3:
            groups += 1
            dev.extend((np.array(c) - np.mean(c, axis=0)).tolist())
dev = np.array(dev) * 1000
radial = np.linalg.norm(dev, axis=1)
vision = {"groups": groups, "sightings": len(dev), "sd_forward_mm": r1(dev[:, 0].std(ddof=1)),
          "sd_left_mm": r1(dev[:, 1].std(ddof=1)), "median_scatter_mm": r1(np.median(radial)),
          "p95_scatter_mm": r1(np.percentile(radial, 95))}
write("vision", [vision], FETCH_IN + "; neighbour positions ([twin] obstacle lines) of items left "
      "in place: >=3 sightings within 2 cm in one run, nudged positions left out")

# Arm-camera calibration: fixed-jaw tip on the ArUco tag vs the camera's tag position
sys.path.insert(0, ARM)
from calibrate_arm_aruco import touch_errors   # noqa: E402
touches = json.load(open(os.path.join(ARM, "logs/aruco_touches.json")))
jp = yaml.safe_load(open(os.path.join(ARM, "config/hardware_parameters.yaml")))["joints"]
err = touch_errors(np.array(touches["hardware"]), np.array(touches["points"]),
                   np.array(jp["signs"], float), np.array(jp["offsets_deg"], float))
write("calibration", [{"touch": i + 1, "error_mm": r1(e)} for i, e in enumerate(err)],
      "Don-t-Lie-to-Delilah-CIndy/logs/aruco_touches.json (10 touches) with the current joint "
      "offsets in config/hardware_parameters.yaml")

# Timing
def tstats(stage, v):
    v = np.array(v, dtype=float)
    return {"stage": stage, "n": len(v), "median_s": r1(np.median(v)), "p90_s": r1(np.percentile(v, 90)),
            "min_s": r1(v.min()), "max_s": r1(v.max())}


last_day = max(a["day"] for a in E)
recent = [a for a in E if a["day"] >= "20261210"]
write("timing", [
    tstats("Detect object", [a["t_seen"] - a["t0"] for a in E if a.get("t_seen")]),
    tstats("Plan (simulation)", [a["plan_s"] for a in recent if a.get("plan_ok")]),
    tstats("Arm motion to tray and home", [a["t_end"] - a["t_plan"] for a in recent if a["outcome"] == "done"]),
    tstats("Request to delivered", [a["t_end"] - a["t0"] for a in recent if a["outcome"] == "done"]),
], FETCH_IN + "; detection over all real-arm tries, the rest since 2026-12-10 (current settings)")

# ---------------------------------------------------------------- speech logs
inter, sessions, heard, wakes = [], 0, 0, 0
for f in sorted(glob.glob(os.path.join(LOGS, "*/speech.log"))):
    txt = open(f, errors="replace").read()
    if "DELILAH MULTIMODAL" not in txt:
        continue
    sessions += 1
    heard += len(re.findall(r"^Heard: ", txt, re.M))
    wakes += len(re.findall(r"Wake word detected", txt))
    cur = None
    for line in txt.splitlines():
        if line.startswith("Detected verbal emotion:"):
            cur = {"verbal": line.split(":", 1)[1].strip(), "synth": []}
            inter.append(cur)
        if cur is None:
            continue
        for key, pat in (("face", r"^Final facial expression: (.*)"), ("fusion", r"^Fusion action: (.*)"),
                         ("final", r"^Final emotion: (.*)"), ("target", r"^Published target object: (.*)"),
                         ("obs_s", r"^Total observation time: ([\d.]+)s"),
                         ("pub_s", r"^ROS 2 publication duration: ([\d.]+)s"),
                         ("noface", r"^No face samples: (\d+)")):
            m = re.match(pat, line)
            if m and key not in cur:
                cur[key] = m.group(1)
        m = re.match(r"^Synthesis time: ([\d.]+) seconds", line)
        if m:
            cur["synth"].append(float(m.group(1)))
emap = {"happy": "sunflower", "sad": "tissues", "angry": "reeses", "bored": "dino"}
fmap = {"Happiness": "happy", "Sadness": "sad", "Anger": "angry", "Neutral": "bored"}
decisive = [i for i in inter if i.get("face") not in (None, "Uncertain")]
published = [i for i in inter if i.get("target")]
write("speech", [{
    "sessions": sessions, "utterances_heard": heard, "wake_words": wakes, "interactions": len(inter),
    "published": len(published),
    "target_matches_emotion_pct": pct(sum(emap.get(i.get("final")) == i["target"] for i in published), len(published)),
    "face_decisive_pct": pct(len(decisive), len(inter)),
    "face_agrees_with_voice_pct": pct(sum(fmap.get(i["face"]) == i["verbal"] for i in decisive), len(decisive)),
    "face_decisive": len(decisive),
    "asked_to_confirm": sum(1 for i in inter if i.get("fusion") == "confirm"),
    "missing_face_frames_pct": pct(sum(1 for i in inter if int(i.get("noface", 0)) > 0), len(inter)),
    "median_face_obs_s": r1(np.median([float(i["obs_s"]) for i in inter if "obs_s" in i]), 2),
    "median_publish_s": r1(np.median([float(i["pub_s"]) for i in inter if "pub_s" in i]), 2),
    "median_tts_synth_s": r1(np.median([v for i in inter for v in i["synth"]]), 2),
}], f"{sessions} speech sessions in {LOGS}/*/speech.log")
emo = collections.Counter(i.get("final") for i in inter)
write("emotions", [{"emotion": e, "object": emap[e], "count": emo.get(e, 0)} for e in ["happy", "angry", "sad", "bored"]],
      f"{sessions} speech sessions in {LOGS}/*/speech.log; final emotion of each interaction")

# ---------------------------------------------------------------- YOLO
rows = []
for line in open(os.path.join(OUT, "yolo_val.jsonl")):
    v = json.loads(line)
    for c in ["all"] + OBJECTS:
        rows.append({"model": v["model"], "class": c, "precision": r1(v[c]["P"], 3), "recall": r1(v[c]["R"], 3),
                     "mAP50": r1(v[c]["mAP50"], 3), "mAP50_95": r1(v[c]["mAP50-95"], 3),
                     "inference_ms": r1(v["speed_ms"]["inference"])})
write("yolo", rows, "out/yolo_val.jsonl from yolo_val.py: Ultralytics val on data/yolo/dataset_delilah.yaml "
      "(203 validation images, 406 labelled objects)")

# ---------------------------------------------------------------- headline
grasp = pct(len(done), len(executed))
write("headline", [{
    "first_day": runs[0][:8], "last_day": runs[-1][:8], "runs": len(runs), "requests": len(E),
    "interrupted": interrupted, "delivered": len(done), "end_to_end_pct": pct(len(done), len(E)),
    "executed": len(executed), "grasp_success_pct": grasp,
    "refused": sum(1 for a in E if a["reason"] in ("too_far", "too_close", "no_safe_plan")),
    "safety_stops": sum(1 for a in E if a["reason"] == "arm"), "plans_run": len(planned),
    "arm_error_mean_mm": r1(P[:, 3].mean()), "arm_error_p95_mm": r1(np.percentile(P[:, 3], 95)),
    "arm_within_5mm_pct": pct(int((P[:, 3] <= 5).sum()), len(P)),
    "calibration_mean_mm": r1(err.mean()), "vision_median_scatter_mm": vision["median_scatter_mm"],
    "median_request_to_delivered_s": r1(np.median([a["t_end"] - a["t0"] for a in recent if a["outcome"] == "done"])),
    "best_distance_pct": max(r["success_pct"] or 0 for r in json.load(open(os.path.join(OUT, "distance.json")))["rows"] if r["object"] == "all"),
    "worst_distance_pct": min(r["success_pct"] or 0 for r in json.load(open(os.path.join(OUT, "distance.json")))["rows"] if r["object"] == "all"),
    "yolo_map50": r1([r for r in rows if r["model"] == "v3" and r["class"] == "all"][0]["mAP50"], 3),
}], FETCH_IN + "; with the arm, vision, calibration and YOLO results above")
print("wrote", sorted(os.listdir(OUT)))
