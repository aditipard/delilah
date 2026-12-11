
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

# Text-to-speech using a fresh process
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

                if text:
                    print("Heard:", text)

                    if wake_word in text.split():
                        print("Wake word detected!")

                        # Stop listening while speaking
                        stream.stop()

                        speak("What emotion are you feeling?")

                        # Clear leftover audio
                        while not audio_queue.empty():
                            audio_queue.get_nowait()

                        # Reset speech recognizer
                        recognizer.Reset()

                        # Resume listening
                        stream.start()

                        print("Returning to idle mode.")

                    else:
                        print("Ignored.")

except KeyboardInterrupt:
    print("\nProgram stopped.")
