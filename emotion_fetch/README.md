# emotion_fetch: vision part

Pipeline: capture -> autolabel (OWLv2) -> hand-check -> train (YOLO) -> calibrate -> ROS 2 vision node.

## Install
    pip install ultralytics transformers torch opencv-python pyyaml pillow   # opencv >= 4.7
    # ROS 2 side needs: rclpy, cv_bridge, sensor_msgs, geometry_msgs, std_msgs (from your ROS install)

## Steps
1. Edit `config/items.yaml` (emotion -> item mapping, measured item heights).
2. `python scripts/capture.py --source 0`   (use the REAL LeKiwi base-camera feed; 300+ frames,
   move items around, change lighting, add clutter/distractors, include frames with only some items)
3. `python scripts/autolabel.py --preview`  then open `data/yolo/preview/` and DELETE bad
   images + labels from `data/yolo/{images,labels}/*/` before training.
4. `python scripts/train.py`  (try `--model yolov8n-seg.pt` only if you hand-fix masks; the
   auto-labels here are boxes only, so stick to detection unless you add SAM masks)
5. Calibrate (see docstring in `emotion_fetch/projection.py`): put an ArUco marker flat on the
   table at a measured (x, y, z) in the arm-base frame, run the calibration CLI once.
6. Run the node (see docstring in `emotion_fetch/vision_node.py`), then test:
       ros2 topic pub --once /target_item std_msgs/String "{data: sad}"
       ros2 topic echo /item_pose

## Interface handed to the manipulation teammate
`/item_pose` : geometry_msgs/PoseStamped, frame `arm_base`, meters.
position = grasp point (table_z + item height); orientation = yaw about z of the object's long axis.
