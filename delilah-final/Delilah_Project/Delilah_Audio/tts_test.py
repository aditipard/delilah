import pyttsx3

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Configure voice properties
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

# Generate speech in a single command
engine.say("Hello, I am Delilah. What emotion are you feeling?")
engine.runAndWait()

print("Speech completed.")