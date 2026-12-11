
import sounddevice as sd

# Audio settings
sample_rate = 16000
duration = 5
microphone = 1
speaker = 3

# Record audio
print("Recording... Speak now!")

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="int16",
    device=microphone
)

sd.wait()
print("Recording complete.")

# Play back recorded audio
print("Playing your recording...")

sd.play(audio, sample_rate, device=speaker)
sd.wait()

print("Microphone test completed.")
