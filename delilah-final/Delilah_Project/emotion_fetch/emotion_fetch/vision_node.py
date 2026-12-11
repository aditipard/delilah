"""ROS 2 vision node: (target item/emotion) + camera image -> grasp point in the arm-base frame.

Subscribes:  <image_topic> (sensor_msgs/Image)   /target_item (std_msgs/String: item name OR emotion)
Publishes:   /item_pose (geometry_msgs/PoseStamped, frame_id=<frame_id>, meters; yaw about z)
             /scene_items (std_msgs/String JSON {item: [x, y, conf, width_m]}: every detected item, raw
                           anchor point on the table, while a target is set; used as obstacles)
             /vision/debug_image (sensor_msgs/Image)
A pose is published only when the last N detections agree (std < max_std_m).
Publish an empty string to /target_item to stop.

Run (after sourcing ROS 2):
  python3 -m emotion_fetch.vision_node --ros-args -p weights:=runs/detect/emotion_items/weights/best.pt \
      -p image_topic:=/base_camera/image_raw
"""
import collections
import json
import math

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO

from .projection import load_calib, pixel_to_base


class VisionNode(Node):
    def __init__(self):
        super().__init__("vision_node")
        for k, v in dict(weights="best.pt", items_yaml="config/items.yaml",
                         calib_yaml="config/calib.yaml", image_topic="/camera/image_raw",
                         frame_id="arm_base", conf_thresh=0.5, window=5, max_std_m=0.01,
                         miss_tolerance=3, jump_reset_m=0.05, agnostic_nms=True,
                         class_conf="sunflower:0.25", helper_weights="").items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731

        self.items = yaml.safe_load(open(g("items_yaml")))["items"]
        self.emotion_to_item = {v["emotion"]: k for k, v in self.items.items()}
        self.K, self.dist, self.T_bc, self.table_z = load_calib(g("calib_yaml"))
        self.model = YOLO(g("weights"))
        self.conf, self.frame_id = g("conf_thresh"), g("frame_id")
        self.window, self.max_std = g("window"), g("max_std_m")
        # A single frame without the target (motion blur, a hand passing) no
        # longer wipes the history; only this many misses in a row do. A
        # detection that jumps further than jump_reset_m from the recent ones
        # means the item was moved: start over at the new place.
        self.miss_tolerance, self.jump_reset = g("miss_tolerance"), g("jump_reset_m")
        self.misses = 0
        # One label per physical object (2026-12-09): YOLO's default NMS works
        # per class, so the dino could also come out as a "sunflower" box on
        # the same spot, and the arm went for the dino when asked for the
        # sunflower. Class-agnostic NMS keeps only the most confident label
        # where boxes of different classes overlap (IoU > 0.7).
        self.agnostic_nms = bool(g("agnostic_nms"))
        # Per-class confidence thresholds, "name:conf,name:conf" (2026-12-09):
        # the sunflower is the model's weakest class (0.30-0.35 where the
        # others score 0.8-0.9), so at the common 0.35 it passed in only a few
        # frames, never 5 in a row -> "not_seen". The stability check (window
        # frames within max_std_m) still filters one-off false detections.
        self.class_conf = {}
        for part in str(g("class_conf")).split(","):
            if ":" in part:
                name, value = part.split(":", 1)
                self.class_conf[name.strip()] = float(value)

        # Helper models per class, "name:weights,name:weights" (2026-12-10): v3
        # (more sunflower images) scored the Reese's 0.02 in the new room where
        # v2 scored 0.87. While looking for such a class, if the main model has
        # no box of it, the helper model's boxes of that class are used instead.
        self.helpers = {}
        for part in str(g("helper_weights")).split(","):
            if ":" in part:
                name, path = part.split(":", 1)
                self.helpers[name.strip()] = YOLO(path.strip())
        if self.helpers:
            self.get_logger().info(f"Helper models for: {sorted(self.helpers)}")

        self.bridge, self.target = CvBridge(), None
        self.hist = collections.deque(maxlen=self.window)
        self.create_subscription(Image, g("image_topic"), self.on_image, 1)
        self.create_subscription(String, "/target_item", self.on_target, 10)
        self.pose_pub = self.create_publisher(PoseStamped, "/item_pose", 10)
        self.dbg_pub = self.create_publisher(Image, "/vision/debug_image", 1)
        self.scene_pub = self.create_publisher(String, "/scene_items", 10)
        self.get_logger().info(f"Ready. Items: {list(self.items)}")

    def on_target(self, msg):
        t = msg.data.strip().lower()
        t = self.emotion_to_item.get(t, t)
        self.target = t if t in self.items else None
        self.hist.clear()
        self.misses = 0
        self.get_logger().info(f"Target set to: {self.target}")

    def project(self, u, v, z):
        return pixel_to_base(u, v, self.K, self.dist, self.T_bc, z)

    def on_image(self, msg):
        if self.target is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        lowest = min([self.conf, *self.class_conf.values()])
        r = self.model.predict(frame, conf=lowest, verbose=False,
                               agnostic_nms=self.agnostic_nms)[0]
        keep = [k for k, b in enumerate(r.boxes)
                if float(b.conf) >= self.class_conf.get(r.names[int(b.cls)], self.conf)]
        if len(keep) < len(r.boxes):
            r = r[keep]
        self.dbg_pub.publish(self.bridge.cv2_to_imgmsg(r.plot(), "bgr8"))

        # Best detection of every known item -> /scene_items (obstacles for the planner)
        scene = {}
        for b in r.boxes:
            name, conf = r.names[int(b.cls)], float(b.conf)
            if name not in self.items or conf <= scene.get(name, (None, 0.0))[1]:
                continue
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
            ax, ay = self.items[name]["anchor"]
            z = self.table_z + self.items[name]["height_m"]
            row = y1 + ay * (y2 - y1)
            q = self.project(x1 + ax * (x2 - x1), row, z)
            left, right = self.project(x1, row, z), self.project(x2, row, z)
            if q is not None:
                # visible width in meters (tells the planner which way the item faces)
                width = (float(np.linalg.norm(left[:2] - right[:2]))
                         if left is not None and right is not None else -1.0)
                scene[name] = ([float(q[0]), float(q[1]), width], conf)
        self.scene_pub.publish(String(data=json.dumps(
            {k: [p[0], p[1], c, p[2]] for k, (p, c) in scene.items()})))

        # Main model missed the target: try that class's helper model.
        if self.target in self.helpers and not any(
                r.names[int(b.cls)] == self.target for b in r.boxes):
            h = self.helpers[self.target].predict(
                frame, conf=self.class_conf.get(self.target, self.conf), verbose=False)[0]
            sel = [k for k, b in enumerate(h.boxes) if h.names[int(b.cls)] == self.target]
            if sel:
                r = h[sel]

        # Best detection of the target class
        best, best_conf = None, 0.0
        for k, b in enumerate(r.boxes):
            if r.names[int(b.cls)] == self.target and float(b.conf) > best_conf:
                best, best_conf = k, float(b.conf)
        if best is None:
            self.misses += 1
            if self.misses >= self.miss_tolerance:
                self.hist.clear()
            return
        self.misses = 0

        item = self.items[self.target]
        x1, y1, x2, y2 = r.boxes.xyxy[best].cpu().numpy()
        ax, ay = item["anchor"]
        u, v = x1 + ax * (x2 - x1), y1 + ay * (y2 - y1)
        p = self.project(u, v, self.table_z + item["height_m"])
        if p is None:
            return

        # Grasp yaw from the segmentation mask if available (long axis), else 0
        yaw = 0.0
        if r.masks is not None:
            poly = r.masks.xy[best].astype(np.float32)
            if len(poly) >= 5:
                box = cv2.boxPoints(cv2.minAreaRect(poly))
                e0, e1 = (box[0], box[1]), (box[1], box[2])
                a, b = max((e0, e1), key=lambda e: np.linalg.norm(e[0] - e[1]))
                pa = self.project(*a, self.table_z)
                pb = self.project(*b, self.table_z)
                if pa is not None and pb is not None:
                    yaw = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
                    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2  # symmetric: (-90, 90]

        if self.hist:
            recent = np.median(np.array(self.hist)[:, :2], axis=0)
            if np.linalg.norm(np.asarray(p[:2]) - recent) > self.jump_reset:
                self.hist.clear()                     # the item was moved
        self.hist.append([p[0], p[1], p[2], yaw])
        if len(self.hist) < self.window:
            return
        arr = np.array(self.hist)
        if np.std(arr[:, :3], axis=0).max() > self.max_std:
            return  # not stable yet

        med = np.median(arr, axis=0)
        out = PoseStamped()
        out.header.stamp, out.header.frame_id = self.get_clock().now().to_msg(), self.frame_id
        out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, med[:3])
        out.pose.orientation.z, out.pose.orientation.w = math.sin(med[3] / 2), math.cos(med[3] / 2)
        self.pose_pub.publish(out)


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
