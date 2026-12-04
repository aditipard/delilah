"""Collect training frames from a camera.
Keys: [s] save one frame   [a] toggle auto-capture   [q] quit --source can be a camera index (0, 1, ...) or a stream URL / video path.
For the LeKiwi base camera streamed over the network, swap the VideoCapture or whatever frame source LeRobot client gives.
"""
import argparse
import pathlib
import time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--interval", type=float, default=0.7, help="auto-capture period (s)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera source {args.source}")

    auto, last, count = False, 0.0, len(list(out.glob("*.jpg")))
    while True:
        ok, frame = cap.read()
        if not ok:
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
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
