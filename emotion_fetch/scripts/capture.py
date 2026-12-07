"""Collect training frames. Drop-in replacement for scripts/capture.py.

Keys: [s] save one frame   [a] toggle auto-capture   [q] quit

Two frame sources:
  1) A camera the computer can see directly (USB webcam, /dev/videoN):
         python scripts/capture.py --source 0
  2) The LeKiwi cameras streamed from the robot via LeRobot's LeKiwiClient
     (start the LeKiwi host on the robot first, same as in your ArUco assignment):
         python scripts/capture.py --lekiwi-ip 192.168.x.x --cam front
     --cam is "front" (base camera) or "wrist" (gripper camera).
     If colors look wrong (blue tissues appear orange), add --swap-rgb.
"""
import argparse
import pathlib
import time

import cv2


class Source:
    def __init__(self, args):
        self.lekiwi = args.lekiwi_ip is not None
        self.cam, self.swap = args.cam, args.swap_rgb
        if self.lekiwi:
            from importlib import import_module

            try:
                lekiwi_module = import_module("lerobot.robots.lekiwi")
            except ImportError:  # older LeRobot versions
                lekiwi_module = import_module("lerobot.common.robots.lekiwi")
            LeKiwiClient = lekiwi_module.LeKiwiClient
            LeKiwiClientConfig = lekiwi_module.LeKiwiClientConfig
            self.robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=args.lekiwi_ip, id=args.robot_id))
            self.robot.connect()
        else:
            src = int(args.source) if args.source.isdigit() else args.source
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                raise SystemExit(f"Could not open camera source {args.source}")

    def read(self):
        """Returns a BGR frame or None."""
        if not self.lekiwi:
            ok, frame = self.cap.read()
            return frame if ok else None
        obs = self.robot.get_observation()
        frame = obs.get(self.cam) if obs else None
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if self.swap else frame

    def close(self):
        if self.lekiwi:
            self.robot.disconnect()
        else:
            self.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index / URL (non-LeKiwi mode)")
    ap.add_argument("--lekiwi-ip", default=None, help="robot IP; enables LeKiwiClient mode")
    ap.add_argument("--robot-id", default="my_lekiwi")
    ap.add_argument("--cam", default="front", help='"front" or "wrist"')
    ap.add_argument("--swap-rgb", action="store_true")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--interval", type=float, default=0.7, help="auto-capture period (s)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Source(args)

    auto, last, count = False, 0.0, len(list(out.glob("*.jpg")))
    try:
        while True:
            frame = src.read()
            if frame is None:
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue
            now = time.time()
            if auto and now - last > args.interval:
                cv2.imwrite(str(out / f"{int(now * 1000)}.jpg"), frame)
                count, last = count + 1, now
            view = frame.copy()
            cv2.putText(view, f"saved={count} auto={'ON' if auto else 'off'}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("capture", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("s"):
                cv2.imwrite(str(out / f"{int(now * 1000)}.jpg"), frame)
                count += 1
            elif k == ord("a"):
                auto = not auto
            elif k == ord("q"):
                break
    finally:
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
