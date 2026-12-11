import sounddevice as sd
import queue
import json
import subprocess
import os
from pathlib import Path
from vosk import Model, KaldiRecognizer

# ==================================================
# PIPER TTS CONFIGURATION
# ==================================================

PIPER_PYTHON = (
    Path.home()
    / "miniconda3"
    / "envs"
    / "delilah_tts"
    / "bin"
    / "python"
)

PIPER_SCRIPT = (
    Path(__file__).resolve().parent / "piper_voice.py"
)

piper_process = None

# ==================================================
# 1. AUDIO CONFIGURATION
# ==================================================

sample_rate = 16000
microphone = None
wake_word = "delilah"

# ==================================================
# 2. CONVERSATION STATES
# ==================================================

IDLE = "IDLE"
WAIT_EMOTION = "WAIT_EMOTION"

state = IDLE

# ==================================================
# 3. EMOTION-TO-OBJECT MAPPING
# ==================================================

emotion_to_object = {
    "happy": "flower",
    "sad": "tissue",
    "angry": "candy",
    "bored": "toy"
}

# ==================================================
# 4. SUPPORTED EMOTION KEYWORDS
# ==================================================

emotion_keywords = {
    "happy": [
        "happy", "joyful", "delighted", "excited",
        "cheerful", "glad", "happiness", "joy"
    ],

    "sad": [
        "sad", "depressed", "unhappy", "lonely",
        "miserable", "upset", "sadness"
    ],

    "angry": [
        "angry", "mad", "furious", "frustrated",
        "annoyed", "irritated", "anger"
    ],

    "bored": [
        "bored", "boredom", "uninterested", "restless"
    ]
}

# ==================================================
# 5. CONVERSATIONAL RESPONSES
# ==================================================

emotion_responses = {
    "happy": "You deserve a flower",

    "sad": "Oh no. Let me get you a tissue.",

    "angry": "That's not good. Here's some candy.",

    "bored": "Get a job"
}

# ==================================================
# 6. AUDIO QUEUE AND VOSK MODEL
# ==================================================

audio_queue = queue.Queue()

model = Model("vosk-model-small-en-us-0.15")
recognizer = KaldiRecognizer(model, sample_rate)

# ==================================================
# 7. MICROPHONE CALLBACK
# ==================================================

def callback(indata, frames, time, status):

    if status:
        print(status)

    audio_queue.put(bytes(indata))

# ==================================================
# 8. PIPER TEXT-TO-SPEECH
# ==================================================

def start_piper():

    global piper_process

    tts_env = os.environ.copy()

    tts_env.pop("PYTHONPATH", None)
    tts_env.pop("PYTHONHOME", None)

    print("Starting Piper voice engine...")

    piper_process = subprocess.Popen(
        [
            str(PIPER_PYTHON),
            str(PIPER_SCRIPT)
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=tts_env
    )

    response = piper_process.stdout.readline().strip()

    if response != "READY":
        stop_piper()
        raise RuntimeError(
            "Piper failed to initialize: " + response
        )

    print("Piper voice engine ready.")


def speak(text):

    print("Delilah:", text)

    if piper_process is None or piper_process.poll() is not None:
        raise RuntimeError("Piper voice engine is not running.")

    # Send text to Piper
    piper_process.stdin.write(
        text.replace("\n", " ") + "\n"
    )
    piper_process.stdin.flush()

    # Wait until speech playback finishes
    response = piper_process.stdout.readline().strip()

    if response != "DONE":

        raise RuntimeError(
            "Piper speech generation failed: " + response
        )


def stop_piper():

    global piper_process

    if piper_process is not None:

        try:

            if piper_process.poll() is None:
                piper_process.stdin.write("exit\n")
                piper_process.stdin.flush()
                piper_process.wait(timeout=5)

        except (BrokenPipeError, subprocess.TimeoutExpired):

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

# ==================================================
# 9. ROS 2 PUBLISHER BRIDGE
# ==================================================

def publish_target(target_object):

    publisher_path = (
        Path(__file__).resolve().parent / "ros_publisher.py"
    )

    ros_env = os.environ.copy()

    # Prevent Conda Python settings from interfering
    # with the system Python ROS 2 environment
    ros_env.pop("PYTHONPATH", None)
    ros_env.pop("PYTHONHOME", None)

    try:

        subprocess.run(
            [
                "/bin/bash",
                "-c",
                'source /opt/ros/jazzy/setup.bash && '
                'exec /usr/bin/python3 "$@"',
                "ros_bridge",
                str(publisher_path),
                target_object
            ],
            env=ros_env,
            check=True
        )

        print("ROS 2 publishing successful.")

    except subprocess.CalledProcessError as error:

        print("ROS 2 publishing failed:", error)

# ==================================================
# 10. INITIALIZE MICROPHONE STREAM
# ==================================================

stream = sd.RawInputStream(
    samplerate=sample_rate,
    blocksize=4000,
    device=microphone,
    dtype="int16",
    channels=1,
    callback=callback
)

# ==================================================
# 11. VOICE RESPONSE AND FEEDBACK PREVENTION
# ==================================================

def respond(text):

    # Stop microphone while Delilah speaks
    stream.stop()

    try:

        speak(text)

    finally:

        # Clear previously captured audio
        while not audio_queue.empty():
            audio_queue.get_nowait()

        # Reset speech recognizer
        recognizer.Reset()

        # Resume listening
        stream.start()

# ==================================================
# 12. MAIN CONVERSATION LOOP
# ==================================================

print("Delilah is in idle mode.")
print("Say 'Delilah' to activate.")
print("ROS 2 target topic: /target_object")
print("Press Ctrl+C to stop.")

try:

    start_piper()

    with stream:

        while True:

            data = audio_queue.get()

            if recognizer.AcceptWaveform(data):

                result = json.loads(recognizer.Result())
                text = result["text"].lower()

                if not text:
                    continue

                print("Heard:", text)

                words = text.split()

                # ==================================
                # STATE 1: WAITING FOR WAKE WORD
                # ==================================

                if state == IDLE:

                    if wake_word in words:

                        print("Wake word detected!")

                        respond(
                            "Hey there! How are you feeling today?"
                        )

                        state = WAIT_EMOTION

                        print("State:", state)

                    else:

                        print("Ignored.")

                # ==================================
                # STATE 2: WAITING FOR EMOTION
                # ==================================

                elif state == WAIT_EMOTION:

                    # End the conversation
                    if (
                        "goodbye" in words
                        or "bye" in words
                        or "thanks" in words
                    ):

                        respond("I hope it helped.")

                        state = IDLE

                        print("State:", state)

                        continue

                    # Detect supported emotions
                    detected_emotions = [
                        emotion
                        for emotion, keywords in emotion_keywords.items()
                        if any(
                            keyword in words
                            for keyword in keywords
                        )
                    ]

                    # ------------------------------
                    # ONE EMOTION DETECTED
                    # ------------------------------

                    if len(detected_emotions) == 1:

                        emotion = detected_emotions[0]

                        target_object = emotion_to_object[emotion]

                        print("Detected emotion:", emotion)
                        print("Target object:", target_object)

                        # Speak the conversational response
                        respond(emotion_responses[emotion])

                        # Publish target object through ROS 2
                        publish_target(target_object)

                        state = WAIT_EMOTION

                        print("State:", state)
                        print("Listening for your next emotion...")

                    # ------------------------------
                    # MULTIPLE EMOTIONS DETECTED
                    # ------------------------------

                    elif len(detected_emotions) > 1:

                        respond(
                            "I heard more than one emotion. "
                            "Which one are you feeling right now?"
                        )

                    # ------------------------------
                    # NO EMOTION DETECTED
                    # ------------------------------

                    else:

                        print(
                            "No emotion detected. Continue listening."
                        )

except KeyboardInterrupt:

    print("\nProgram stopped.")

finally:

    stop_piper()

    print("Piper voice engine stopped.")