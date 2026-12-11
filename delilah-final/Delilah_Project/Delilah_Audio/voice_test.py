import pyttsx3

engine = pyttsx3.init()

voices = engine.getProperty("voices")

# Select female voice
engine.setProperty("voice", voices[1].id)

# Voice settings
engine.setProperty("rate", 180)
engine.setProperty("volume", 1.0)

engine.say(
    "Hi there! I'm Delilah. How are you feeling today?"
)

engine.runAndWait()