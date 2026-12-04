"""ROS 2 vision node: (target item/emotion) + camera image -> grasp point in the arm-base frame.

Subscribes:  <image_topic> (sensor_msgs/Image)   /target_item (std_msgs/String: item name OR emotion)
Publishes:   /item_pose (geometry_msgs/PoseStamped, frame_id=<frame_id>, meters; yaw about z)
             /vision/debug_image (sensor_msgs/Image)
A pose is published only when the last N detections agree (std < max_std_m).
Publish an empty string to /target_item to stop.

Run (after sourcing ROS 2):
  python3 -m emotion_fetch.vision_node --ros-args -p weights:=runs/detect/emotion_items/weights/best.pt \
      -p image_topic:=/base_camera/image_raw
"""
import collections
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
                         frame_id="arm_base", conf_thresh=0.5, window=5, max_std_m=0.01).items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731

        self.items = yaml.safe_load(open(g("items_yaml")))["items"]
        self.emotion_to_item = {v["emotion"]: k for k, v in self.items.items()}
        self.K, self.dist, self.T_bc, self.table_z = load_calib(g("calib_yaml"))
        self.model = YOLO(g("weights"))
        self.conf, self.frame_id = g("conf_thresh"), g("frame_id")
        self.window, self.max_std = g("window"), g("max_std_m")

        self.bridge, self.target = CvBridge(), None
        self.hist = collections.deque(maxlen=self.window)
        self.create_subscription(Image, g("image_topic"), self.on_image, 1)
        self.create_subscription(String, "/target_item", self.on_target, 10)
        self.pose_pub = self.create_publisher(PoseStamped, "/item_pose", 10)
        self.dbg_pub = self.create_publisher(Image, "/vision/debug_image", 1)
        self.get_logger().info(f"Ready. Items: {list(self.items)}")

    def on_target(self, msg):
        t = msg.data.strip().lower()
        t = self.emotion_to_item.get(t, t)
        self.target = t if t in self.items else None
        self.hist.clear()
        self.get_logger().info(f"Target set to: {self.target}")

    def project(self, u, v, z):
        return pixel_to_base(u, v, self.K, self.dist, self.T_bc, z)

    def on_image(self, msg):
        if self.target is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        r = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        self.dbg_pub.publish(self.bridge.cv2_to_imgmsg(r.plot(), "bgr8"))

        # Best detection of the target class
        best, best_conf = None, 0.0
        for k, b in enumerate(r.boxes):
            if r.names[int(b.cls)] == self.target and float(b.conf) > best_conf:
                best, best_conf = k, float(b.conf)
        if best is None:
            self.hist.clear()
            return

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
