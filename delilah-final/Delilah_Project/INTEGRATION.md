# Delilah: full system integration

"Hey Delilah, I am sad" → Delilah picks up the tissues and sets them down in
front of you.

## How the three parts connect

```
Delilah_Multimodal (speech + face)            emotion_fetch (vision)
  "hey delilah, i'm sad" -> sad -> tissues      YOLO on the LeKiwi base camera
        |                                         ^                |
        | /target_object "tissues"                | /target_item   | /item_pose (arm_base frame)
        v                                         |                | /scene_items (all items, JSON)
  Don-t-Lie-to-Delilah-CIndy/delilah_fetch_node.py  <---------------+
        |
        |  digital_twin.py: builds the MuJoCo scene with the objects where the
        |  camera sees them, starts from the real arm pose, and runs the SAME
        |  PickAndPlace controller as the simulation. Only a plan that passes all
        |  of the simulation's physics checks is used.
        v
  hardware_executor.py --/arm_commands--> lekiwi_ros robot_node --> real arm
                       <--/arm_state-----
```

| Emotion | Object | YOLO class |
|---|---|---|
| happy | sunflower | sunflower |
| sad | tissues | tissues |
| angry | Reese's | reeses |
| bored | dino | dino |

The object is placed where the simulation's blue bin is: about 15 cm forward
and 30 cm to the robot's LEFT (base frame x=0.15, y=0.30). There is no real bin;
keep that patch of table clear and have the person sit on that side. Move it
with `tray.center_world` in `Don-t-Lie-to-Delilah-CIndy/config/environment.yaml`.

## Running

```bash
cd ~/"backups for Movement Delihkajsa/Delilah_Project"
./run_delilah.sh                 # plan only: the arm is read but never moves
./run_delilah.sh --view          # same, and watch each plan in the MuJoCo viewer
./run_delilah.sh --execute       # the real arm fetches
./run_delilah.sh --no-speech     # test without talking:
ros2 topic pub --once /target_object std_msgs/String "{data: tissues}"
ros2 topic echo /fetch_status    # busy:/planned:/done:/failed:<object>[:reason]
```

Close any terminals already running the camera, vision node, robot node or
multimodal app first; the launcher refuses to start a second copy.
Logs go to `logs/<date_time>/`.

Ctrl+C stops everything. The robot driver turns the motors off when it exits,
so the arm goes limp. Stop only when the arm is resting.

## Before the first `--execute`

1. Run in plan mode with `--view` for each object. Check that the twin's arm
   starts in the same pose as the real arm and the object sits where it really is.
2. Verify the joint mapping: with the robot node in read-only mode, move the
   arm by hand to a few poses and compare `/arm_state` with the simulation's
   joint convention (`ros2 topic echo /arm_state`). Then set in
   `Don-t-Lie-to-Delilah-CIndy/config/hardware_parameters.yaml`:
   `mapping_verified: true` and `allow_motion: true`.
3. First runs go at `safety.max_joint_velocity_deg` (5 deg/s, so a fetch
   takes several minutes). Raise `execution.max_joint_speed_deg_s` in
   `config/fetch.yaml` once it behaves.
4. Keep a hand on the power switch.

## Placing the objects

* Put them within 0.12–0.42 m in front of the arm and ±0.22 m to the side,
  at least 2–3 cm apart, all visible to the base camera.
* The tissue pack works best standing on its short edge and turned **edge-on**
  to the robot (the narrow 23 mm side facing it), so the gripper closes across
  its thickness. With its wide side facing the robot the simulation finds no
  grasp that doesn't tip it over, and the fetch fails safely.
* Orientation is estimated from how wide each item looks to the camera
  (facing / 30° / 60° / edge-on). If you train a segmentation model, its mask
  orientation is used instead.

## What protects the real robot

* A plan reaches the arm only if the simulated pick-and-place passed: no
  collisions, object not disturbed before grasping, both jaws in contact,
  lifted 5 cm, released inside the drop area. Failed attempts retry with the
  next grasp candidate (`twin.max_attempts`).
* Plans stay 2.5° inside every joint limit, and the whole plan is checked
  against `RobotControl.validate` before the arm moves.
* `allow_motion`, `mapping_verified` and "exactly one robot driver" gates
  from `robot_control.py` are kept.
* A joint more than 12° from its command for 1 s (collision or stall) makes
  the arm stop and hold its position.
* The jaw stops on the object well before 0 %. That stall is detected and the
  grip is held 10 % tighter. A jaw that closes on nothing makes the arm open
  and back out along its approach path.
* Servo sag under gravity is corrected at the end of each move (small
  integral correction, max 4°).

## Files added or changed

| Where | File | What |
|---|---|---|
| Don-t-Lie-to-Delilah-CIndy | `delilah_fetch_node.py` | new: ROS coordinator |
| | `digital_twin.py` | new: vision poses → simulation → verified plan |
| | `hardware_executor.py` | new: streams the plan to the real arm |
| | `config/fetch.yaml` | new: every integration setting |
| | `simulation/simulator.py` | `placements=` argument, `set_arm()` |
| | `robot_control.py` | `node_name` argument |
| emotion_fetch | `emotion_fetch/vision_node.py` | also publishes `/scene_items` |
| Delilah_Multimodal | `delilah_multimodal_linux.py` | uses the local `ros_publisher.py` (Delilah_Audio's copy rejected the new object names) |
| Delilah_Project | `run_delilah.sh` | new: one-command launcher |

All existing simulation commands (`python main.py --object tissues --view`) work as before.

## Tuning (`config/fetch.yaml`)

* `vision.center_offset_m`: vision aims at an item's front-bottom edge.
  This is how far the true center sits behind it, used when orientation is
  unknown.
* `execution.grip_squeeze_pct`, `empty_grasp_pct`: grip force and
  missed-grasp threshold.
* `twin.return_to_start_pose`: after placing, go back to where the arm
  started (default) or to the simulation's home pose.
