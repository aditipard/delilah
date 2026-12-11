
import sounddevice as sd
import queue
import json
from vosk import Model, KaldiRecognizer

# Audio settings
sample_rate = 16000
microphone = 1

# Create a queue to store incoming audio
audio_queue = queue.Queue()

# Load the pretrained Vosk model
model = Model("vosk-model-small-en-us-0.15")

# Initialize the speech recognizer
recognizer = KaldiRecognizer(model, sample_rate)

# Function to receive microphone audio
def callback(indata, frames, time, status):
    if status:
        print(status)

    audio_queue.put(bytes(indata))

# Start listening
print("Listening... Speak into your microphone.")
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

            # Retrieve audio from the queue
            data = audio_queue.get()

            # Send audio to Vosk
            if recognizer.AcceptWaveform(data):

                # Convert JSON result into Python dictionary
                result = json.loads(recognizer.Result())

                # Extract recognized text
                text = result["text"]

                if text:
                    print("Recognized:", text)

except KeyboardInterrupt:
    print("\nSpeech recognition stopped.")
