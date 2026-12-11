import sounddevice as sd
import queue
import json
from vosk import Model, KaldiRecognizer, SetLogLevel

# Configuration
MODEL_PATH = "vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000
MIC_DEVICE = None

audio_queue = queue.Queue()

# Load Vosk model
SetLogLevel(-1)

model = Model(MODEL_PATH)
recognizer = KaldiRecognizer(model, SAMPLE_RATE)

# Audio callback
def callback(indata, frames, time_info, status):
    if status:
        print(status)

    audio_queue.put(bytes(indata))

# Speech recognition
print("Delilah Linux speech recognition started.")
print("Speak into the microphone.")
print("Press Ctrl+C to stop.\n")

try:
    with sd.RawInputStream(
        device=MIC_DEVICE,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="int16",
        channels=1,
        callback=callback
    ):
        while True:
            data = audio_queue.get()

            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "")

                if text:
                    print(f"Recognized: {text}")

except KeyboardInterrupt:
    print("\nSpeech recognition stopped.")