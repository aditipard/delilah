import subprocess

# Text-to-speech function
def speak(text):
    print(f"Delilah: {text}")

    subprocess.run(
        ["espeak-ng", text],
        check=True
    )

# Test multiple voice responses
speak("Hello, I am Delilah. How are you feeling today?")

speak("I am glad that you are happy.")

speak("Here is a flower for you.")

speak("Goodbye. See you later!")