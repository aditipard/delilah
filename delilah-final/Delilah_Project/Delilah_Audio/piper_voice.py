import sys
import time
import wave
import json
import tempfile
import subprocess
from pathlib import Path
from piper_tts import PiperVoice

# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "piper_voices"
    / "en_US-hfc_female-medium.onnx"
)

# ==================================================
# 2. LOAD MODEL ONCE
# ==================================================

start = time.perf_counter()

voice = PiperVoice.load(str(MODEL_PATH))

load_time = time.perf_counter() - start

print(
    f"Piper model loaded in {load_time:.3f} seconds",
    file=sys.stderr,
    flush=True
)

print("READY", flush=True)

# ==================================================
# 3. LIVE SPEECH SYNTHESIS
# ==================================================

def speak(text):

    start = time.perf_counter()

    with tempfile.TemporaryDirectory() as temp_dir:

        audio_path = Path(temp_dir) / "response.wav"

        # Generate speech dynamically
        with wave.open(str(audio_path), "wb") as wav_file:

            voice.synthesize_wav(text, wav_file)

        synthesis_time = time.perf_counter() - start

        print(
            f"Synthesis time: {synthesis_time:.3f} seconds",
            file=sys.stderr,
            flush=True
        )

        # Play generated speech
        subprocess.run(
            ["aplay", "-q", str(audio_path)],
            check=True
        )

# ==================================================
# 4. WAIT FOR TEXT FROM AUDIO MODULE
# ==================================================

for line in sys.stdin:

    text = line.strip()

    if text.lower() == "exit":
        break

    if not text:
        continue

    try:

        speak(text)

        # Notify audio module that playback is finished
        print("DONE", flush=True)

    except Exception as error:

        print(
            "ERROR " + json.dumps(str(error)),
            flush=True
        )