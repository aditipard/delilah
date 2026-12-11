import sounddevice as sd
import numpy as np
import time

SAMPLE_RATE = 16000
BLOCK_SIZE = 4000
MIC_DEVICE = None  # Use Ubuntu's default input device

def callback(indata, frames, time_info, status):
    if status:
        print(status)

    volume = np.sqrt(np.mean(indata ** 2))
    bar = "#" * min(int(volume * 200), 50)

    print(f"Volume: {volume:.4f} | {bar}")

print("Microphone test started.")
print("Speak into the microphone.")
print("Press Ctrl+C to stop.")

try:
    with sd.InputStream(
        device=MIC_DEVICE,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        dtype="float32",
        callback=callback
    ):
        while True:
            time.sleep(0.1)

except KeyboardInterrupt:
    print("\nMicrophone test completed.")
    