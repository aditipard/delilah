"""How far off is the vision node's Reese's position?  (camera only, the arm never moves)

At each spot: the camera measures the ArUco tag centre (true position, ~6 mm),
then the Reese's cup is put centred on the tag and YOLO (same weights as
vision_node) detects it. Afterwards 'analyze' compares, per spot, the true
position with:
  current   what vision_node reports today: box centre, at the cup's top height
  shift     current + one constant correction
  bottom    the bottom-centre of the box, ON the table (that point's height is
            known exactly), pushed back along the camera ray by a fitted distance
            (= what config/fetch.yaml center_offset_m does for the other items)
Spots are saved to logs/vision_vs_tag.json after each one (quit and resume any time).

Run (system up in Terminal 1, any mode; motors may be off):
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    cd /home/team5/delilah-final
    ~/miniconda3/envs/vision/bin/python vision_vs_tag.py
Prompt: Enter = new spot, analyze, undo, q.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from scipy.optimize import least_squares
from sensor_msgs.msg import Image

EF = "/home/team5/backups for Movement Delihkajsa/Delilah_Project/emotion_fetch"
sys.path.insert(0, EF)
from emotion_fetch.projection import load_calib, pixel_to_base  # noqa: E402

WEIGHTS = f"{EF}/runs/detect/emotion_items_v2/weights/best.pt"
CALIB = f"{EF}/config/calib.yaml"
ITEMS = f"{EF}/config/items.yaml"
SPOTS = Path(__file__).resolve().parent / "Don-t-Lie-to-Delilah-CIndy" / "logs" / "vision_vs_tag.json"
MARKER_ID = 0


class Camera:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("vision_vs_tag")
        self.bridge = CvBridge()
        self.frame, self.stamp = None, 0
        self.node.create_subscription(Image, "/image_raw", self.on_image, 1)
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        self.K, self.dist, self.T_bc, self.table_z = load_calib(CALIB)
        from ultralytics import YOLO
        self.yolo = YOLO(WEIGHTS)

    def on_image(self, msg):
        self.frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.stamp += 1

    def frames(self, n, timeout=15.0):
        """Yield n fresh frames."""
        end, last, got = time.monotonic() + timeout, self.stamp, 0
        while got < n and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.stamp != last and self.frame is not None:
                last = self.stamp
                got += 1
                yield self.frame.copy()

    def tag(self):
        pts = []
        for img in self.frames(15):
            corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            if ids is None or MARKER_ID not in ids.flatten():
                continue
            p0, p1, p2, p3 = corners[list(ids.flatten()).index(MARKER_ID)].reshape(4, 2).astype(float)
            d1, d2 = p2 - p0, p3 - p1
            s = np.cross(p1 - p0, d2) / np.cross(d1, d2)
            u, v = p0 + s * d1
            p = pixel_to_base(u, v, self.K, self.dist, self.T_bc, self.table_z)
            if p is not None:
                pts.append(p)
        return np.median(pts, axis=0) if len(pts) >= 3 else None

    def cup_box(self):
        boxes = []
        for img in self.frames(10):
            r = self.yolo.predict(img, conf=0.35, verbose=False)[0]
            best = None
            for b in r.boxes:
                if r.names[int(b.cls)] == "reeses" and (best is None or float(b.conf) > best[1]):
                    best = (b.xyxy[0].cpu().numpy(), float(b.conf))
            if best is not None:
                boxes.append([*best[0], best[1]])
        return np.median(boxes, axis=0) if len(boxes) >= 3 else None


# ---------------------------------------------------------------- analysis

def project(u, v, z):
    K, dist, T, _ = load_calib(CALIB)
    p = pixel_to_base(u, v, K, dist, T, z)
    return None if p is None else p[:2]


def methods(box, table_z, cam_xy, height, anchor):
    x1, y1, x2, y2 = box[:4]
    ax, ay = anchor
    current = project(x1 + ax * (x2 - x1), y1 + ay * (y2 - y1), table_z + height)
    bottom = project((x1 + x2) / 2, y2, table_z)
    ray = bottom - cam_xy
    return current, bottom, ray / np.linalg.norm(ray)


def analyze(spots):
    _, _, T, table_z = load_calib(CALIB)
    cam_xy = np.asarray(T)[:2, 3]
    item = yaml.safe_load(open(ITEMS))["items"]["reeses"]
    rows = []
    for i, s in enumerate(spots, 1):
        x1, y1, x2, y2 = s["box"]
        if (project((x1 + x2) / 2, y2, table_z) is None
                or project((x1 + x2) / 2, (y1 + y2) / 2, table_z + item["height_m"]) is None):
            print(f"  spot {i}: box does not project onto the table, skipped")
            continue
        cur, bot, ray = methods(np.array(s["box"]), table_z, cam_xy, item["height_m"], item["anchor"])
        rows.append((np.array(s["tag"][:2]), cur, bot, ray))
    n = len(rows)

    def err(a, b):
        return np.linalg.norm(a - b) * 1000

    cur_err = np.array([err(c, t) for t, c, _, _ in rows])
    cur_vec = np.array([(c - t) * 1000 for t, c, _, _ in rows])

    def fit_shift(idx):
        return np.mean([rows[i][0] - rows[i][1] for i in idx], axis=0)

    def fit_offset(idx):
        # distance d along the ray: tag ~ bottom + d * ray
        return float(np.mean([np.dot(rows[i][0] - rows[i][2], rows[i][3]) for i in idx]))

    shift = fit_shift(range(n))
    off = fit_offset(range(n))
    shift_err = np.array([err(c + shift, t) for t, c, _, _ in rows])
    bot_err = np.array([err(b + off * r, t) for t, _, b, r in rows])
    loo_shift = np.array([err(rows[i][1] + fit_shift([k for k in range(n) if k != i]), rows[i][0])
                          for i in range(n)])
    loo_bot = np.array([err(rows[i][2] + fit_offset([k for k in range(n) if k != i]) * rows[i][3],
                            rows[i][0]) for i in range(n)])

    print(f"\n{n} spots.  vision error (mm) = reported position minus true tag position")
    print("  spot  tag x,y (cm)     current [fwd, left] = dist   shift   bottom")
    for i, (t, *_rest) in enumerate(rows):
        print(f"  {i+1:3d}   {t[0]*100:5.1f} {t[1]*100:+5.1f}    "
              f"[{cur_vec[i][0]:+4.0f} {cur_vec[i][1]:+4.0f}] = {cur_err[i]:3.0f}      "
              f"{shift_err[i]:4.0f}   {bot_err[i]:4.0f}")
    print(f"\n  current method : mean {cur_err.mean():.0f} mm, worst {cur_err.max():.0f} mm")
    print(f"  shift          : correction fwd {shift[0]*1000:+.0f} mm, left {shift[1]*1000:+.0f} mm"
          f" -> predicting unseen spots {loo_shift.mean():.0f} mm (worst {loo_shift.max():.0f})")
    print(f"  bottom         : push back {off*1000:.0f} mm along the camera ray"
          f" -> predicting unseen spots {loo_bot.mean():.0f} mm (worst {loo_bot.max():.0f})")
    if n < 4:
        print("  (fewer than 4 spots: the 'unseen spots' numbers are not reliable yet)")


def main():
    spots = json.loads(SPOTS.read_text())["spots"] if SPOTS.exists() else []
    if spots:
        print(f"Loaded {len(spots)} earlier spots from {SPOTS.name}.")
    print("Loading YOLO...", flush=True)
    cam = Camera()
    print("Spread 5-6 spots over where the cup will be: near/far (23-38 cm), left/centre/right.\n"
          "Enter = new spot, 'analyze', 'undo', 'q'.\n")

    def save():
        SPOTS.write_text(json.dumps({"spots": spots}, indent=1))

    try:
        while True:
            cmd = input(f"[{len(spots)} spots] Lay the tag flat (no cup), hands away, Enter "
                        "(or analyze/undo/q): ").strip().lower()
            if cmd == "q":
                return
            if cmd == "undo":
                if spots:
                    spots.pop(); save(); print("  removed the last spot")
                continue
            if cmd == "analyze":
                if len(spots) < 2:
                    print("  Need at least 2 spots."); continue
                analyze(spots)
                continue
            tag = cam.tag()
            if tag is None:
                print("  Tag not found. Flat, lit, fully in view?"); continue
            print(f"  tag centre: x={tag[0]*100:.1f} cm  y={tag[1]*100:+.1f} cm")
            input("  Put the Reese's cup CENTRED on the tag, hands away, Enter: ")
            box = cam.cup_box()
            if box is None:
                print("  YOLO did not find the Reese's cup. Spot not recorded."); continue
            spots.append({"tag": [round(float(v), 4) for v in tag],
                          "box": [round(float(v), 1) for v in box[:4]], "conf": round(float(box[4]), 2)})
            save()
            _, _, T, table_z = load_calib(CALIB)
            item = yaml.safe_load(open(ITEMS))["items"]["reeses"]
            cur, _, _ = methods(box, table_z, np.asarray(T)[:2, 3], item["height_m"], item["anchor"])
            d = (cur - tag[:2]) * 1000
            print(f"  vision would report x={cur[0]*100:.1f} y={cur[1]*100:+.1f} cm -> off by "
                  f"forward {d[0]:+.0f} mm, left {d[1]:+.0f} mm  (YOLO conf {box[4]:.2f})")
            print("  Recorded. Take the cup off for the next spot.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        cam.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
