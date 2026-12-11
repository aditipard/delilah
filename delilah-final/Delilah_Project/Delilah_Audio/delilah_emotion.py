
import sounddevice as sd
import queue
import json
import subprocess
import sys
from vosk import Model, KaldiRecognizer

# Audio settings
sample_rate = 16000
microphone = 1
wake_word = "delilah"

# Conversation states
IDLE = "IDLE"
WAIT_EMOTION = "WAIT_EMOTION"

state = IDLE

# Emotion keywords
emotions = ["sad", "angry", "happy"]

# Audio queue
audio_queue = queue.Queue()

# Load Vosk model
model = Model("vosk-model-small-en-us-0.15")
recognizer = KaldiRecognizer(model, sample_rate)

# Microphone callback
def callback(indata, frames, time, status):
    if status:
        print(status)

    audio_queue.put(bytes(indata))

# Text-to-speech
def speak(text):
    print("Delilah:", text)

    subprocess.run([
        sys.executable,
        "-c",
        """
import pyttsx3
import sys

engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)
engine.say(sys.argv[1])
engine.runAndWait()
""",
        text
    ], check=True)

# Initialize microphone stream
stream = sd.RawInputStream(
    samplerate=sample_rate,
    blocksize=4000,
    device=microphone,
    dtype="int16",
    channels=1,
    callback=callback
)

# Speak without listening to own voice
def respond(text):
    stream.stop()

    speak(text)

    while not audio_queue.empty():
        audio_queue.get_nowait()

    recognizer.Reset()
    stream.start()

print("Delilah is in idle mode.")
print("Say 'Delilah' to activate.")
print("Press Ctrl+C to stop.")

try:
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

                # STATE 1: Waiting for wake word
                if state == IDLE:

                    if wake_word in words:
                        print("Wake word detected!")

                        respond(
                            "What emotion are you feeling?"
                        )

                        state = WAIT_EMOTION
                        print("State:", state)

                    else:
                        print("Ignored.")

                # STATE 2: Waiting for emotion
                elif state == WAIT_EMOTION:

                    detected_emotions = [
                        emotion for emotion in emotions
                        if emotion in words
                    ]

                    if len(detected_emotions) == 1:

                        emotion = detected_emotions[0]

                        print("Detected emotion:", emotion)

                        respond(
                            f"You are feeling {emotion}."
                        )

                        state = IDLE
                        print("State:", state)

                    else:
                        respond(
                            "Please tell me one emotion. "
                            "Sad, angry, or happy."
                        )

except KeyboardInterrupt:
    print("\nProgram stopped.")
