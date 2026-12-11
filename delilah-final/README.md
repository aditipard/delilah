# Delilah — final project

Delilah is an emotion-aware fetch robot built on a LeKiwi arm. A person says how they feel,
Delilah checks their face, picks the matching object, finds it with a camera, plans and
checks the grasp in a MuJoCo digital twin, then picks it up and drops it in a tray.

| Emotion | Object fetched |
|---|---|
| Happy | Sunflower |
| Angry | Reese's cup |
| Sad | Tissues |
| Bored | Dino toy |

## Pipeline

```
speech + face (Delilah_Multimodal) --/target_object--> fetch coordinator
fetch coordinator --/target_item--> vision (emotion_fetch, YOLO) --/item_pose--> fetch coordinator
fetch coordinator: digital twin (MuJoCo) plans + verifies --/arm_commands--> real LeKiwi arm
```

All parts talk over ROS 2 Jazzy.

## What is where

| Folder / file | Contents |
|---|---|
| `run_delilah.sh` | Starts the whole system (cameras, vision, speech, fetch coordinator, arm driver). |
| `Don-t-Lie-to-Delilah-CIndy/` | Arm side: fetch coordinator (`delilah_fetch_node.py`), digital twin (`digital_twin.py`), grasp planners (`control/`), hardware executor, MuJoCo simulation, configs (`config/fetch.yaml`, `config/hardware_parameters.yaml`), plan memory, ArUco calibration and tick logs. |
| `Delilah_Project/emotion_fetch/` | Vision: YOLO dataset, training runs and weights (`runs/detect/emotion_items_v3` is in use; `emotion_items_v2` is a helper for the Reese's), ROS 2 vision node. |
| `Delilah_Project/Delilah_Multimodal/` | Speech and emotion app: wake word, Vosk speech recognition, HSEmotion face check, emotion fusion, Piper voice, publishes the object to ROS 2. |
| `Delilah_Project/Delilah_Audio/`, `Delilah_FER/` | Speech/voice models and facial-emotion experiments used by the multimodal app. |
| `Delilah_Project/logs/` | One folder per run with the fetch, vision, speech, camera and arm-driver logs. |
| `metrics/` | `pipeline_metrics.py` recomputes the performance figures from the logs; `yolo_val.py` validates the detectors; `out/` holds the results. |
| `aruco_check.py`, `vision_vs_tag.py`, `yolo_view.py` | Camera calibration checks and a live YOLO viewer. |
| `*.bak_before_*` | Dated copies kept before each change, for reference. |

## Running

The scripts use absolute paths from the robot's computer (`/home/team5/...`), so they run as-is
only on that machine.

```bash
conda deactivate
cd /home/team5/delilah-final
./run_delilah.sh --execute               # full pipeline with speech and face
./run_delilah.sh --execute --no-speech   # trigger by hand instead:
ros2 topic pub --once /target_object std_msgs/String "{data: reeses}"
./run_delilah.sh --probe --no-speech     # arm stops open at the grasp pose to check aim
```

## Performance (Dec 8–11, 2026)

From `metrics/pipeline_metrics.py` over 124 runs:

- 200 real-arm fetch requests, 43 delivered; 50.6 % grasp success once the arm reached the object.
- Grasp success depends on distance from the arm base: 28 % at 20–26 cm, 63 % at 26–30 cm, 82 % at 30–34 cm.
- Arm reaches its planned grasp point within 3.3 mm on average (95 % within 6 mm).
- Camera repeatability 2.6 mm median; arm–camera calibration agreement 14 mm mean.
- YOLO v3: precision 0.88, recall 0.90, mAP@0.5 0.92 on 203 validation images.
- Median 55 s from request to delivery.
