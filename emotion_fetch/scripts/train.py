"""Fine-tune YOLO on the auto-labeled (and hand-corrected) dataset."""
import argparse

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/dataset.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n-seg.pt gives masks -> grasp yaw")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="emotion_items")
    args = ap.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, device=device, name=args.name,
        batch=16, patience=15,
        # Table-top, roughly top-down view: rotations/flips are safe; lighting varies a lot
        # (glossy table!) so lean on color/brightness augmentation.
        degrees=20, flipud=0.5, fliplr=0.5, hsv_h=0.02, hsv_s=0.6, hsv_v=0.5, mosaic=1.0,
    )
    metrics = model.val()
    print("mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()
