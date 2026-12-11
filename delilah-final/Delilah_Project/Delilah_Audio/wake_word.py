
import sounddevice as sd
import queue
import json
from vosk import Model, KaldiRecognizer

# Audio settings
sample_rate = 16000
microphone = 1

# Wake word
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

print("Delilah is in idle mode.")
print("Say 'Delilah' to activate the robot.")
print("Press Ctrl+C to stop.")

try:
    with sd.RawInputStream(
        samplerate=sample_rate,
        blocksize=4000,
        device=microphone,
        dtype="int16",
        channels=1,
        callback=callback
    ):
        while True:

            data = audio_queue.get()

            if recognizer.AcceptWaveform(data):

                result = json.loads(recognizer.Result())
                text = result["text"].lower()

                if text:
                    print("Heard:", text)

                    # Check for wake word
                    if wake_word in text.split():
                        print("Wake word detected!")
                        print("Delilah activated.")
                        print("What emotion are you feeling?")
                        print("Returning to idle mode.")

                    else:
                        print("Ignored. Waiting for Delilah.")

except KeyboardInterrupt:
    print("\nProgram stopped.")
