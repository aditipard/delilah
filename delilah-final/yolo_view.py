"""Live YOLO window: the robot camera with every detected object boxed, all the time.

Read-only: it only watches /image_raw, so it can run next to ./run_delilah.sh
(the arm, speech and planner are not affected). Uses the same model and the
same confidence thresholds as the robot's vision node.

Robot NOT running (opens the camera itself):
    ~/miniconda3/envs/vision/bin/python /home/team5/delilah-final/yolo_view.py --direct

Robot running (./run_delilah.sh owns the camera; watch its images instead):
    conda deactivate
    source /opt/ros/jazzy/setup.bash
    ~/miniconda3/envs/vision/bin/python /home/team5/delilah-final/yolo_view.py
Press q in the window (or Ctrl+C) to quit.
"""

import argparse
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from ultralytics import YOLO

EF = "/home/team5/Delilah_Project/emotion_fetch"
BASE_CAM = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:4:1.0-video-index0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=f"{EF}/runs/detect/emotion_items_v3/weights/best.pt")
    ap.add_argument("--topic", default="/image_raw")
    ap.add_argument("--conf", type=float, default=0.35, help="threshold for most objects (robot uses 0.35)")
    ap.add_argument("--class-conf", default="sunflower:0.25", help="per-object thresholds, as on the robot")
    ap.add_argument("--direct", action="store_true",
                    help="open the camera directly (only when ./run_delilah.sh is NOT running)")
    ap.add_argument("--device", default=BASE_CAM)
    ap.add_argument("--fps", type=float, default=5.0, help="max detections per second (keeps CPU free for the robot)")
    args = ap.parse_args()

    class_conf = {}
    for part in args.class_conf.split(","):
        if ":" in part:
            name, value = part.split(":")
            class_conf[name.strip()] = float(value)
    lowest = min([args.conf, *class_conf.values()])

    model = YOLO(args.weights)
    bridge = CvBridge()
    last = [0.0]
    count = [0]

    def show(frame):
        r = model.predict(frame, conf=lowest, verbose=False, agnostic_nms=True)[0]
        keep = [k for k, b in enumerate(r.boxes)
                if float(b.conf) >= class_conf.get(r.names[int(b.cls)], args.conf)]
        r = r[keep]
        found = ", ".join(f"{r.names[int(b.cls)]} {float(b.conf):.2f}" for b in r.boxes) or "nothing"
        count[0] += 1
        if count[0] % 10 == 0:
            print(f"seen: {found}", flush=True)
        cv2.imshow("YOLO view (q to quit)", r.plot())
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    if args.direct:
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            print(f"Cannot open {args.device}. If ./run_delilah.sh is running, "
                  "drop --direct (the robot already has the camera).", flush=True)
            return
        print(f"Camera {args.device} open, model {args.weights}", flush=True)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera stopped sending images.", flush=True)
                    break
                if not show(frame):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return

    rclpy.init()
    node = rclpy.create_node("yolo_view")

    def on_image(msg):
        now = time.time()
        if now - last[0] < 1.0 / args.fps:
            return
        last[0] = now
        if not show(bridge.imgmsg_to_cv2(msg, "bgr8")):
            raise KeyboardInterrupt

    node.create_subscription(Image, args.topic, on_image, 1)
    print(f"Watching {args.topic} with {args.weights}", flush=True)

    def no_images():
        if count[0] == 0:
            print(f"No images on {args.topic} yet. Is the camera running "
                  "(./run_delilah.sh in Terminal 1)? If the robot is not running, use --direct.", flush=True)
    node.create_timer(5.0, no_images)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
