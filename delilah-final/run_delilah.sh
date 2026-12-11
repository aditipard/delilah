#!/usr/bin/env bash
# Start the complete Delilah system on the Beelink:
#
#   speech + face (Delilah_Multimodal) --/target_object--> fetch coordinator
#   fetch coordinator --/target_item--> vision (emotion_fetch) --/item_pose--> fetch coordinator
#   fetch coordinator: digital twin (MuJoCo) plans + verifies --/arm_commands--> real LeKiwi arm
#
# Usage:
#   ./run_delilah.sh                plan only: the arm is read, never moved (motors off)
#   ./run_delilah.sh --execute      the real arm fetches the object (motors on)
#   ./run_delilah.sh --view         also show every plan in the MuJoCo viewer
#   ./run_delilah.sh --probe        motors on, but the arm stops at the grasp pose with
#                                   the jaws open (checks accuracy), then backs out
#   ./run_delilah.sh --no-speech    skip the speech/face app; trigger by hand:
#        ros2 topic pub --once /target_object std_msgs/String "{data: tissues}"
#
# Before --execute: set allow_motion and mapping_verified to true in
# Don-t-Lie-to-Delilah-CIndy/config/hardware_parameters.yaml (see INTEGRATION.md).
#
# Ctrl+C stops everything. The robot driver switches the motors off when it
# stops, so the arm goes limp: stop with the arm resting, not holding an object.

set -u

ROOT="/home/team5/backups for Movement Delihkajsa/Delilah_Project"   # vision, speech, logs
CINDY="/home/team5/delilah-final/Don-t-Lie-to-Delilah-CIndy"     # newest arm code (grasp tolerance)
FETCH_DIR="$ROOT/emotion_fetch"
MM_DIR="$ROOT/Delilah_Multimodal"
LEKIWI_NODE="/home/team5/delilah/src/lekiwi_ros/lekiwi_ros/robot_node.py"

VISION_PY="$HOME/miniconda3/envs/vision/bin/python"          # rclpy + YOLO + MuJoCo + lerobot
MM_PY="$HOME/miniconda3/envs/delilah_multimodal/bin/python"  # Vosk + HSEmotion

PORT="${LEKIWI_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114640-if00}"
ROBOT_ID="${LEKIWI_ID:-usb-1a86_USB_Single_Serial_5B8E114640-if00}"   # calibration file name in ~/.cache/huggingface/lerobot/calibration/robots/lekiwi/
# Base camera by USB port (survives /dev/videoN renumbering). Face camera is on port 2.
BASE_CAM="${BASE_CAM:-/dev/v4l/by-path/pci-0000:00:14.0-usb-0:4:1.0-video-index0}"
WEIGHTS="${WEIGHTS:-runs/detect/emotion_items_v3/weights/best.pt}"
# Per-object helper model (2026-12-10): v3 missed the Reese's in the new room, v2 saw it at 0.87.
# Used only while looking for that object and only when the main model finds none. "" = off.
HELPER_WEIGHTS="${HELPER_WEIGHTS-reeses:runs/detect/emotion_items_v2/weights/best.pt}"

EXECUTE=0; VIEW=""; SPEECH=1; PROBE=""
for arg in "$@"; do
    case "$arg" in
        --execute)   EXECUTE=1 ;;
        --view)      VIEW="--view" ;;
        --probe)     EXECUTE=1; PROBE="--probe" ;;
        --no-speech) SPEECH=0 ;;
        -h|--help)   sed -n 2,22p "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

# Refuse to start a second copy of anything (two drivers on one arm is dangerous).
if pgrep -af "robot_node.py|v4l2_camera_node|emotion_fetch.vision_node|delilah_fetch_node.py|delilah_multimodal_linux.py" \
        | grep -v pgrep; then
    echo "The processes above are already running. Stop them first (Ctrl+C in their terminals)."
    exit 1
fi

for f in "$VISION_PY" "$MM_PY" "$LEKIWI_NODE" "$PORT" "$BASE_CAM" "$FETCH_DIR/$WEIGHTS"; do
    [ -e "$f" ] || { echo "Missing: $f"; exit 1; }
done

# ROS setup scripts use unset variables: relax `set -u` while sourcing.
set +u
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
set -u

LOGS="$ROOT/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGS"
PIDS=()

cleanup() {
    trap - EXIT INT TERM
    echo; echo "Stopping Delilah..."
    # Stop in reverse order: the fetch node holds the arm before the driver exits.
    # SIGTERM, not SIGINT: background jobs of a script ignore SIGINT.
    # rclpy shuts a node down cleanly on SIGTERM.
    for (( i=${#PIDS[@]}-1; i>=0; i-- )); do
        pkill -TERM -P "${PIDS[i]}" 2>/dev/null     # children of subshell wrappers
        kill -TERM "${PIDS[i]}" 2>/dev/null
        sleep 0.5
    done
    wait 2>/dev/null
    echo "Logs: $LOGS"
}
trap cleanup EXIT INT TERM

wait_for() {   # wait_for <log> <text> <seconds>
    for _ in $(seq "$3"); do
        grep -q "$2" "$1" 2>/dev/null && return 0
        sleep 1
    done
    echo "Timed out waiting for '$2' in $1:"; tail -n 20 "$1"; exit 1
}

if [ "$EXECUTE" = 1 ]; then MOTORS=true; EXEC_FLAG="--execute"; else MOTORS=false; EXEC_FLAG=""; fi

# Driver loop rate (2026-12-10: 20 Hz, was the driver default 10). Must match
# execution.tick_s in Don-t-Lie-to-Delilah-CIndy/config/fetch.yaml (1 / DRIVER_HZ).
DRIVER_HZ="${DRIVER_HZ:-20.0}"
echo "== 1/5 LeKiwi driver (motors: $MOTORS, $DRIVER_HZ Hz)"
"$VISION_PY" -u "$LEKIWI_NODE" --ros-args -p port:="$PORT" -p robot_id:="$ROBOT_ID" \
    -p enable_motors:="$MOTORS" -p rate_hz:="$DRIVER_HZ" > "$LOGS/robot.log" 2>&1 &
PIDS+=($!)

echo "== 2/5 Base camera ($BASE_CAM)"
ros2 run v4l2_camera v4l2_camera_node --ros-args -p video_device:="$BASE_CAM" \
    -p image_size:="[640,480]" > "$LOGS/camera.log" 2>&1 &
PIDS+=($!)

echo "== 3/5 Vision node"
( cd "$FETCH_DIR" && exec "$VISION_PY" -u -m emotion_fetch.vision_node --ros-args \
    -p weights:="$WEIGHTS" -p image_topic:=/image_raw \
    -p items_yaml:="/home/team5/delilah-final/vision_config/items.yaml" \
    -p conf_thresh:=0.35 -p max_std_m:=0.015 \
    -p helper_weights:="$HELPER_WEIGHTS" ) > "$LOGS/vision.log" 2>&1 &
PIDS+=($!)
wait_for "$LOGS/vision.log" "Ready" 60

echo "== 4/5 Fetch coordinator (digital twin + arm)"
( cd "$CINDY" && exec "$VISION_PY" -u delilah_fetch_node.py $EXEC_FLAG $PROBE $VIEW ) \
    > >(tee "$LOGS/fetch.log" | sed -u 's/^/[fetch] /') 2>&1 &
PIDS+=($!)
wait_for "$LOGS/fetch.log" "Delilah fetch ready" 60

if [ "$SPEECH" = 1 ]; then
    echo "== 5/5 Speech + face: say 'Delilah', then how you feel (\"I'm sad\")"
    echo "        or name the object (\"Delilah, bring me the dino\")"
    # The multimodal env is Python 3.14: keep ROS's Python 3.12 paths out of it.
    ( cd "$MM_DIR" && exec env -u PYTHONPATH "$MM_PY" -u delilah_multimodal_linux.py ) \
        > >(tee "$LOGS/speech.log") 2>&1 &
    PIDS+=($!)
else
    echo "== 5/5 Speech skipped. Trigger with:"
    echo '   ros2 topic pub --once /target_object std_msgs/String "{data: tissues}"'
fi

echo "Logs: $LOGS   (Ctrl+C to stop)"
wait
