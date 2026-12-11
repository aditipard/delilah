import json
import queue
import re
import time
import subprocess
import sys
from pathlib import Path

import sounddevice as sd

from vosk import Model, KaldiRecognizer, SetLogLevel

from fer_engine import FEREngine
from emotion_fusion import EmotionFusion


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR.parent
    / "Delilah_Audio"
    / "vosk-model-small-en-us-0.15"
)

SAMPLE_RATE = 16000

BLOCK_SIZE = 4000

MIC_DEVICE = 1

CAMERA_INDEX = 0

OBSERVATION_DURATION = 3.0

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

# Initialize facial expression recognition

fer = FEREngine()

# Initialize multimodal decision algorithm

fusion = EmotionFusion()

# Initialize conversation variables

state = IDLE

pending_emotion = None

audio_queue = queue.Queue()


# ==================================================
# 4. AUDIO CALLBACK
# ==================================================

def audio_callback(indata, frames, time_info, status):

    if status:
        print(status)

    audio_queue.put(bytes(indata))


# ==================================================
# 5. CLEAR AUDIO QUEUE
# ==================================================

def clear_audio_queue():

    while True:

        try:

            audio_queue.get_nowait()

        except queue.Empty:

            break


# ==================================================
# 6. CREATE MICROPHONE STREAM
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
# 7. DELILAH RESPONSE
# ==================================================

def respond(message):

    print(f"\nDelilah: {message}")

    # Pause microphone during speech
    was_active = stream.active

    if was_active:

        stream.stop()

    clear_audio_queue()

    recognizer.Reset()

    try:

        # Run TTS in a separate subprocess
        subprocess.run(
            [
                sys.executable,
                str(BASE_DIR / "tts_helper.py"),
                message
            ],
            check=True
        )

    except Exception as error:

        print(f"TTS error: {error}")

    finally:

        # Remove any remaining audio
        clear_audio_queue()

        recognizer.Reset()

        # Resume microphone
        if was_active:

            stream.start()


# ==================================================
# 8. SIMULATED ROS 2 PUBLICATION
# ==================================================

def publish_target(target):

    if target is None:
        return

    print("\n----------------------------------------")
    print("SIMULATED ROS 2 PUBLICATION")
    print("----------------------------------------")
    print("Topic: /target_object")
    print("Message type: std_msgs/msg/String")
    print(f'Data: "{target}"')
    print("----------------------------------------")

    # Actual ROS 2 publication will be added
    # during Beelink deployment.


# ==================================================
# 9. FINAL EMOTION RESPONSE
# ==================================================

def complete_decision(decision):

    global state
    global pending_emotion

    # Only accepted decisions may generate
    # a target object.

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
# 10. BASIC NEGATION CHECK
# ==================================================

def ambiguous_statement(text):

    return bool(
        re.search(
            r"\b(not|never|don't|dont)\b",
            text.lower()
        )
    )


# ==================================================
# 11. FACIAL OBSERVATION AND FUSION
# ==================================================

def analyze_face_and_compare(verbal_emotion):

    global state
    global pending_emotion

    state = ANALYZE_FACE

    print(f"\nState: {state}")

    print(f"Verbal emotion: {verbal_emotion}")

    respond("Hmm, let me see.")

    # Pause microphone while observing the face.
    # This prevents unwanted audio from accumulating.

    stream.stop()

    clear_audio_queue()

    recognizer.Reset()

    start = time.perf_counter()

    try:

        facial_result = fer.observe(
            duration=OBSERVATION_DURATION,
            camera_index=CAMERA_INDEX,
            show_preview=True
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

    # Compare speech and facial results

    decision = fusion.compare(
        verbal_emotion,
        facial_emotion
    )

    print(f"Fusion action: {decision['action']}")

    print(f"Reason: {decision['reason']}")

    # ==============================================
    # AGREEMENT OR INCONCLUSIVE FACIAL RESULT
    # ==============================================

    if decision["action"] == "accept":

        complete_decision(decision)

    # ==============================================
    # DISAGREEMENT
    # ==============================================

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
# 12. PROCESS RECOGNIZED SPEECH
# ==================================================

def process_speech(text):

    global state
    global pending_emotion

    text = text.lower().strip()

    if not text:
        return

    print(f"\nHeard: {text}")

    # ==============================================
    # STATE 1: IDLE
    # ==============================================

    if state == IDLE:

        if fusion.contains_phrase(text, WAKE_WORD):

            print("Wake word detected!")

            state = WAIT_EMOTION

            print(f"State: {state}")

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
    # STATE 2: WAIT_EMOTION
    # ==============================================

    if state == WAIT_EMOTION:

        verbal_emotion = fusion.detect_emotion(text)

        # Ignore unrelated speech.

        if verbal_emotion is None:

            return

        # Avoid accepting multiple emotions.

        if verbal_emotion == "multiple":

            respond(
                "Which emotion are you "
                "feeling the most?"
            )

            return

        # Basic negation protection.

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
    # STATE 3: WAIT_CONFIRMATION
    # ==============================================

    if state == WAIT_CONFIRMATION:

        decision = fusion.confirm(
            text,
            pending_emotion
        )

        print(
            f"Confirmation action: "
            f"{decision['action']}"
        )

        print(
            f"Reason: {decision['reason']}"
        )

        if decision["action"] == "accept":

            # No second facial observation.
            # Respect the user's final response.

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

            # The original emotion is no longer valid.
            # Wait for a new explicit emotion.

            pending_emotion = None

            respond(decision["response"])

        elif pending_emotion is None:

            # After a rejection, a bare "yes" must
            # not restore the rejected emotion.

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

        else:

            respond(decision["response"])


# ==================================================
# 13. MAIN APPLICATION
# ==================================================

print("\n========================================")
print("DELILAH MULTIMODAL SYSTEM")
print("========================================")

print("Speech recognition: Vosk")

print("Facial recognition: HSEmotion ONNX")

print("Temporal averaging: 5 samples")

print("Facial observation: 3 seconds")

print("Majority voting: Enabled")

print("Emotion fusion: Enabled")

print("Voice output: Microsoft Zira TTS")

print("ROS 2 output: Simulated")

print("========================================")

print(f"\nState: {state}")

print("Say 'Delilah' to activate.")

print("Press Ctrl+C to exit.\n")


try:

    with stream:

        while True:

            data = audio_queue.get()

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

    clear_audio_queue()

    print("Delilah multimodal system stopped.")