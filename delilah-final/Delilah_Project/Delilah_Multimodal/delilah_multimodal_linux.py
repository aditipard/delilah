import json
import queue
import re
import time
import os
import subprocess
from pathlib import Path

import sounddevice as sd

from vosk import Model, KaldiRecognizer, SetLogLevel

from fer_engine import FEREngine
from emotion_fusion import EmotionFusion
from object_request import detect_object_request

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

AUDIO_DIR = BASE_DIR.parent / "Delilah_Audio"

MODEL_PATH = (
    AUDIO_DIR / "vosk-model-small-en-us-0.15"
)

PIPER_PYTHON = (
    Path.home()
    / "miniconda3"
    / "envs"
    / "delilah_tts"
    / "bin"
    / "python"
)

PIPER_SCRIPT = AUDIO_DIR / "piper_voice.py"
# Local publisher: accepts sunflower / tissues / reeses / dino
# (Delilah_Audio's copy still only accepts the old flower / tissue / candy / toy).
ROS_PUBLISHER_SCRIPT = BASE_DIR / "ros_publisher.py"

SAMPLE_RATE = 16000

BLOCK_SIZE = 4000

# Use Linux default microphone
MIC_DEVICE = None

# External USB camera (face camera, USB port 2). Opened by its fixed USB-port path:
# the /dev/videoN numbers swap after a reboot (2026-12-10: index 2 became the
# robot's base camera). Was CAMERA_INDEX = 2.
CAMERA_INDEX = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2:1.0-video-index0"

OBSERVATION_DURATION = 3.0

SHOW_CAMERA_PREVIEW = True

WAKE_WORD = "delilah"

# ==================================================
# 2. STATE DEFINITIONS
# ==================================================

IDLE = "IDLE"
WAIT_EMOTION = "WAIT_EMOTION"
ANALYZE_FACE = "ANALYZE_FACE"
WAIT_CONFIRMATION = "WAIT_CONFIRMATION"
RESPOND = "RESPOND"

# ==================================================
# 3. INITIALIZE MODULES
# ==================================================

SetLogLevel(-1)

if not MODEL_PATH.is_dir():

    raise FileNotFoundError(
        f"Vosk model not found: {MODEL_PATH}"
    )

print("Loading Vosk speech recognition model...")

model = Model(str(MODEL_PATH))

recognizer = KaldiRecognizer(
    model,
    SAMPLE_RATE
)

print("Vosk model loaded successfully.")

fer = FEREngine()

fusion = EmotionFusion()

state = IDLE

pending_emotion = None

audio_queue = queue.Queue()

piper_process = None

# ==================================================
# 4. AUDIO CALLBACK
# ==================================================

def audio_callback(indata, frames, time_info, status):

    if status:
        print(status)

    audio_queue.put(bytes(indata))


def clear_audio_queue():

    while True:

        try:
            audio_queue.get_nowait()

        except queue.Empty:
            break

# ==================================================
# 5. MICROPHONE STREAM
# ==================================================

stream = sd.RawInputStream(
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    device=MIC_DEVICE,
    dtype="int16",
    channels=1,
    callback=audio_callback
)

# ==================================================
# 6. START PERSISTENT PIPER PROCESS
# ==================================================

def start_piper():

    global piper_process

    if not PIPER_PYTHON.is_file():

        raise FileNotFoundError(
            f"Piper Python not found: {PIPER_PYTHON}"
        )

    if not PIPER_SCRIPT.is_file():

        raise FileNotFoundError(
            f"Piper script not found: {PIPER_SCRIPT}"
        )

    print("Starting persistent Piper voice engine...")

    env = os.environ.copy()

    env.pop("PYTHONPATH", None)

    env.pop("PYTHONHOME", None)

    piper_process = subprocess.Popen(
        [
            str(PIPER_PYTHON),
            str(PIPER_SCRIPT)
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env
    )

    # Wait for Piper model initialization
    while True:

        line = piper_process.stdout.readline()

        if not line:

            raise RuntimeError(
                "Piper process stopped during startup."
            )

        line = line.strip()

        if line == "READY":

            print("Piper voice engine ready.")

            break

        print(f"Piper: {line}")

# ==================================================
# 7. PIPER SPEECH OUTPUT
# ==================================================

def speak(message):

    if (
        piper_process is None
        or piper_process.poll() is not None
    ):

        raise RuntimeError(
            "Piper voice engine is not running."
        )

    message = message.replace("\n", " ").strip()

    piper_process.stdin.write(message + "\n")

    piper_process.stdin.flush()

    while True:

        line = piper_process.stdout.readline()

        if not line:

            raise RuntimeError(
                "Piper process stopped unexpectedly."
            )

        line = line.strip()

        if line == "DONE":

            break

        if line.startswith("ERROR"):

            raise RuntimeError(line)

        print(f"Piper: {line}")

# ==================================================
# 8. STOP PIPER PROCESS
# ==================================================

def stop_piper():

    global piper_process

    if piper_process is None:
        return

    try:

        if piper_process.poll() is None:

            piper_process.stdin.write("exit\n")

            piper_process.stdin.flush()

            piper_process.wait(timeout=5)

    except (
        BrokenPipeError,
        subprocess.TimeoutExpired
    ):

        piper_process.terminate()

        try:

            piper_process.wait(timeout=2)

        except subprocess.TimeoutExpired:

            piper_process.kill()

            piper_process.wait()

    finally:

        if piper_process.stdin:
            piper_process.stdin.close()

        if piper_process.stdout:
            piper_process.stdout.close()

        piper_process = None

        print("Piper voice engine stopped.")

# ==================================================
# 9. DELILAH RESPONSE
# ==================================================

def respond(message):

    print(f"\nDelilah: {message}")

    was_active = stream.active

    if was_active:

        stream.stop()

    clear_audio_queue()

    recognizer.Reset()

    start = time.perf_counter()

    try:

        speak(message)

    except Exception as error:

        print(f"Piper TTS error: {error}")

    finally:

        clear_audio_queue()

        recognizer.Reset()

        if was_active:

            stream.start()

    print(
        f"TTS and playback duration: "
        f"{time.perf_counter() - start:.2f}s"
    )

# ==================================================
# 10. ACTUAL ROS 2 PUBLICATION
# ==================================================

def publish_target(target):

    if target is None:
        return

    valid_targets = {
        "sunflower",
        "tissues",
        "reeses",
        "dino"
    }

    if target not in valid_targets:

        print(f"Invalid target object: {target}")

        return

    if not ROS_PUBLISHER_SCRIPT.is_file():

        print("ROS 2 publisher script not found.")

        return

    print("\n----------------------------------------")
    print("ROS 2 TARGET PUBLICATION")
    print("----------------------------------------")

    print("Topic: /target_object")
    print("Message type: std_msgs/msg/String")
    print(f'Data: "{target}"')

    # Prevent Conda Python paths from interfering
    # with the ROS 2 system Python environment.

    env = os.environ.copy()

    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    start = time.perf_counter()

    try:

        subprocess.run(
            [
                "/bin/bash",
                "-c",
                'source /opt/ros/jazzy/setup.bash && '
                'exec /usr/bin/python3 "$@"',
                "ros_bridge",
                str(ROS_PUBLISHER_SCRIPT),
                target
            ],
            env=env,
            check=True,
            timeout=15
        )

        print("ROS 2 publisher completed successfully.")

    except subprocess.CalledProcessError as error:

        print(f"ROS 2 publication failed: {error}")

    except subprocess.TimeoutExpired:

        print("ROS 2 publication timed out.")

    except OSError as error:

        print(f"ROS 2 execution error: {error}")

    finally:

        print(
            f"ROS 2 publication duration: "
            f"{time.perf_counter() - start:.2f}s"
        )

        print("----------------------------------------")

# ==================================================
# 11. COMPLETE EMOTION DECISION
# ==================================================

def complete_decision(decision):

    global state
    global pending_emotion

    if decision["action"] != "accept":

        return

    state = RESPOND

    print(f"\nState: {state}")

    print(
        f"Final emotion: "
        f"{decision['emotion']}"
    )

    print(
        f"Decision reason: "
        f"{decision['reason']}"
    )

    respond(decision["response"])

    publish_target(
        decision["target_object"]
    )

    pending_emotion = None

    state = WAIT_EMOTION

    print(f"\nState: {state}")

# ==================================================
# 12. BASIC NEGATION CHECK
# ==================================================

def ambiguous_statement(text):

    return bool(
        re.search(
            r"\b(not|never|don't|dont)\b",
            text.lower()
        )
    )

# ==================================================
# 13. FACIAL OBSERVATION AND FUSION
# ==================================================

def analyze_face_and_compare(verbal_emotion):

    global state
    global pending_emotion

    state = ANALYZE_FACE

    print(f"\nState: {state}")

    print(f"Verbal emotion: {verbal_emotion}")

    respond("Hmm, let me see.")

    # Pause microphone during facial observation
    stream.stop()

    clear_audio_queue()

    recognizer.Reset()

    start = time.perf_counter()

    try:

        facial_result = fer.observe(
            duration=OBSERVATION_DURATION,
            camera_index=CAMERA_INDEX,
            show_preview=SHOW_CAMERA_PREVIEW
        )

    except Exception as error:

        print(f"Facial observation error: {error}")

        facial_result = {
            "emotion": "Uncertain",
            "reason": "Facial observation failed",
            "vote_ratio": 0.0
        }

    finally:

        clear_audio_queue()

        recognizer.Reset()

        stream.start()

    observation_time = (
        time.perf_counter() - start
    )

    facial_emotion = facial_result["emotion"]

    print("\n========================================")

    print("MULTIMODAL COMPARISON")

    print("========================================")

    print(f"Verbal emotion: {verbal_emotion}")

    print(f"Facial expression: {facial_emotion}")

    print(
        f"Facial voting agreement: "
        f"{facial_result['vote_ratio'] * 100:.2f}%"
    )

    print(
        f"Total observation time: "
        f"{observation_time:.2f}s"
    )

    decision = fusion.compare(
        verbal_emotion,
        facial_emotion
    )

    print(f"Fusion action: {decision['action']}")

    print(f"Reason: {decision['reason']}")

    if decision["action"] == "accept":

        complete_decision(decision)

    elif decision["action"] == "confirm":

        pending_emotion = verbal_emotion

        state = WAIT_CONFIRMATION

        print(f"\nState: {state}")

        respond(decision["response"])

    else:

        pending_emotion = None

        state = WAIT_EMOTION

        respond(decision["response"])

# ==================================================
# 13b. DIRECT OBJECT REQUEST ("bring me the dino")
# ==================================================

OBJECT_REPLIES = {
    "sunflower": "Sure! Let me get you the sunflower.",
    "tissues": "Of course. Let me get you a tissue.",
    "reeses": "Sure! Let me get you some candy.",
    "dino": "Sure! Let me get you the dino.",
}


def handle_object_request(text):
    # Fetch an object the user named directly. True if one was asked for.

    global state
    global pending_emotion

    target = detect_object_request(text)

    if target is None:

        return False

    print(f"Direct object request: {target}")

    state = RESPOND

    respond(OBJECT_REPLIES[target])

    publish_target(target)

    pending_emotion = None

    state = WAIT_EMOTION

    print(f"\nState: {state}")

    return True

# ==================================================
# 14. PROCESS RECOGNIZED SPEECH
# ==================================================

def process_speech(text):

    global state
    global pending_emotion

    text = text.lower().strip()

    if not text:
        return

    print(f"\nHeard: {text}")

    # ==============================================
    # IDLE STATE
    # ==============================================

    if state == IDLE:

        if fusion.contains_phrase(text, WAKE_WORD):

            print("Wake word detected!")

            state = WAIT_EMOTION

            print(f"State: {state}")

            # "Delilah, bring me the dino" in one breath
            if handle_object_request(text):

                return

            respond(
                "Hey there! "
                "How are you feeling today?"
            )

        return

    # ==============================================
    # END CONVERSATION
    # ==============================================

    if fusion.detect_exit(text):

        respond("I hope it helped.")

        pending_emotion = None

        state = IDLE

        print(f"\nState: {state}")

        print("Say 'Delilah' to activate.")

        return

    # ==============================================
    # DIRECT OBJECT REQUEST (any awake state)
    # ==============================================

    if handle_object_request(text):

        return

    # ==============================================
    # WAIT FOR VERBAL EMOTION
    # ==============================================

    if state == WAIT_EMOTION:

        verbal_emotion = fusion.detect_emotion(text)

        if verbal_emotion is None:

            return

        if verbal_emotion == "multiple":

            respond(
                "Which emotion are you "
                "feeling the most?"
            )

            return

        if ambiguous_statement(text):

            respond(
                "Could you clarify "
                "how you're feeling?"
            )

            return

        print(
            f"Detected verbal emotion: "
            f"{verbal_emotion}"
        )

        analyze_face_and_compare(
            verbal_emotion
        )

        return

    # ==============================================
    # WAIT FOR VERBAL CONFIRMATION
    # ==============================================

    if state == WAIT_CONFIRMATION:

        # User previously rejected original emotion
        if pending_emotion is None:

            new_emotion = fusion.detect_emotion(text)

            if (
                new_emotion in fusion.object_mapping
                and not ambiguous_statement(text)
            ):

                decision = fusion.final_decision(
                    new_emotion,
                    "User provided a replacement emotion"
                )

                complete_decision(decision)

            else:

                respond(
                    "Please tell me how you're feeling."
                )

            return

        decision = fusion.confirm(
            text,
            pending_emotion
        )

        print(
            f"Confirmation action: "
            f"{decision['action']}"
        )

        print(f"Reason: {decision['reason']}")

        if decision["action"] == "accept":

            complete_decision(decision)

        elif decision["action"] == "exit":

            respond(decision["response"])

            pending_emotion = None

            state = IDLE

            print(f"State: {state}")

        elif (
            decision["reason"]
            == "User rejected original emotion"
        ):

            pending_emotion = None

            respond(decision["response"])

        else:

            respond(decision["response"])

# ==================================================
# 15. MAIN APPLICATION
# ==================================================

print("\n========================================")

print("DELILAH MULTIMODAL - LINUX")

print("========================================")

print("Platform: Beelink MINI S")

print("Speech recognition: Vosk")

print("Facial recognition: HSEmotion ONNX")

print("Camera: External USB camera")

print("Temporal averaging: 5 samples")

print("Facial observation: 3 seconds")

print("Majority voting: Enabled")

print("Emotion fusion: Enabled")

print("Voice output: Piper HFC Female")

print("ROS 2 output: Active")
print("ROS 2 topic: /target_object")

print("========================================")

try:

    start_piper()

    print(f"\nState: {state}")

    print("Say 'Delilah' to activate.")

    print("Press Ctrl+C to exit.\n")

    with stream:

        while True:

            try:

                data = audio_queue.get(timeout=0.5)

            except queue.Empty:

                continue

            if recognizer.AcceptWaveform(data):

                result = json.loads(
                    recognizer.Result()
                )

                text = result.get(
                    "text", ""
                ).strip()

                if text:

                    process_speech(text)

except KeyboardInterrupt:

    print("\nStopping Delilah...")

finally:

    stream.close()

    clear_audio_queue()

    stop_piper()

    print("Delilah multimodal system stopped.")