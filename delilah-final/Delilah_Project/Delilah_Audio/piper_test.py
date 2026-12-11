import time
import wave
import subprocess
from pathlib import Path
from piper import PiperVoice

# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

model_path = (
    Path(__file__).resolve().parent
    / "piper_voices"
    / "en_US-hfc_female-medium.onnx"
)

# ==================================================
# 2. LOAD MODEL ONCE
# ==================================================

print("Loading Piper voice model...")

start = time.perf_counter()

voice = PiperVoice.load(str(model_path))

load_time = time.perf_counter() - start

print(f"Model loading time: {load_time:.3f} seconds")

# ==================================================
# 3. LIVE TEXT-TO-SPEECH
# ==================================================

def speak(text):

    print("Delilah:", text)

    start = time.perf_counter()

    with wave.open("piper_test.wav", "wb") as wav_file:

        voice.synthesize_wav(text, wav_file)

    synthesis_time = time.perf_counter() - start

    print(f"Synthesis time: {synthesis_time:.3f} seconds")

    subprocess.run(
        ["aplay", "-q", "piper_test.wav"],
        check=True
    )

# ==================================================
# 4. CONTINUOUS TEST LOOP
# ==================================================

print("\nPiper is ready.")
print("Type any sentence to hear Delilah speak.")
print("Type 'exit' to stop.\n")

while True:

    text = input("Enter text: ").strip()

    if text.lower() == "exit":
        break

    if text:
        speak(text)

print("Program stopped.")