"""Validate the YOLO detectors (v3 in use, v2 the Reese's helper) on the held-out
validation split; prints one JSON line per model. Run with the vision env:
  ~/miniconda3/envs/vision/bin/python yolo_val.py > out/yolo_val.jsonl"""
import json, os
from ultralytics import YOLO
os.chdir("/home/team5/Delilah_Project/emotion_fetch")
for tag, w in (("v3", "runs/detect/emotion_items_v3/weights/best.pt"),
               ("v2", "runs/detect/emotion_items_v2/weights/best.pt")):
    r = YOLO(w).val(data="data/yolo/dataset_delilah.yaml", imgsz=640, split="val",
                    plots=False, verbose=False, project="/tmp/yolo_val", name=tag, exist_ok=True)
    out = {"model": tag, "images": 203,
           "all": dict(zip(["P", "R", "mAP50", "mAP50-95"], map(float, r.mean_results())))}
    for i, c in enumerate(r.box.ap_class_index):
        p, rc, ap50, ap = r.box.class_result(i)
        out[r.names[int(c)]] = {"P": float(p), "R": float(rc), "mAP50": float(ap50), "mAP50-95": float(ap)}
    out["speed_ms"] = r.speed
    print(json.dumps(out), flush=True)
