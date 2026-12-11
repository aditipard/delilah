
import sounddevice as sd
import queue
import json
import subprocess
import sys
from vosk import Model, KaldiRecognizer

# Audio settings
sample_rate = 16000
microphone = 1
wake_word = "delilah"

# Conversation states
IDLE = "IDLE"
WAIT_EMOTION = "WAIT_EMOTION"

state = IDLE

# Emotion-to-object mapping
emotion_to_object = {
    "happy": "flower",
    "sad": "tissue",
    "angry": "candy",
    "bored": "toy"
}

# Supported emotion keywords
# Emotion synonyms
emotion_keywords = {
    "happy": [
        "happy", "joyful", "delighted", "excited",
        "cheerful", "glad", "happiness", "joy"
    ],

    "sad": [
        "sad", "depressed", "unhappy", "lonely",
        "miserable", "upset", "sadness"
    ],

    "angry": [
        "angry", "mad", "furious", "frustrated",
        "annoyed", "irritated", "anger"
    ],

    "bored": [
        "bored", "boredom", "uninterested", "restless"
    ]
}
# Conversational responses
emotion_responses = {
    "happy": (
        "You deserve a flower"
    ),

    "sad": (
        "Oh no. Let me get you a tissue."
    ),

    "angry": (
        "That's not good Here's some candy"
    ),

    "bored": (
        "Get a job"
    )
}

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

# Text-to-speech

def speak(text):
    print("Delilah:", text)

    subprocess.run([
        sys.executable,
        "-c",
        """
import pyttsx3
import sys

engine = pyttsx3.init()

# Select Microsoft Zira female voice
voices = engine.getProperty("voices")
engine.setProperty("voice", voices[1].id)

# Configure voice properties
engine.setProperty("rate", 180)
engine.setProperty("volume", 1.0)

engine.say(sys.argv[1])
engine.runAndWait()
""",
        text
    ], check=True)


# Initialize microphone stream
stream = sd.RawInputStream(
    samplerate=sample_rate,
    blocksize=4000,
    device=microphone,
    dtype="int16",
    channels=1,
    callback=callback
)

# Speak without listening to own voice
def respond(text):
    stream.stop()

    speak(text)

    while not audio_queue.empty():
        audio_queue.get_nowait()

    recognizer.Reset()
    stream.start()

print("Delilah is in idle mode.")
print("Say 'Delilah' to activate.")
print("Press Ctrl+C to stop.")

try:
    with stream:
        while True:
            data = audio_queue.get()

            if recognizer.AcceptWaveform(data):

                result = json.loads(recognizer.Result())
                text = result["text"].lower()

                if not text:
                    continue

                print("Heard:", text)

                words = text.split()

                # STATE 1: Waiting for wake word
                if state == IDLE:

                    if wake_word in words:
                        print("Wake word detected!")

                        respond(
                            "Hey there! How are you feeling today?"
                        )

                        state = WAIT_EMOTION
                        print("State:", state)

                    else:
                        print("Ignored.")

                # STATE 2: Waiting for emotion
                elif state == WAIT_EMOTION:
                        # End the conversation
                    if "goodbye" in words or "bye" in words or "thanks" in words:
                        respond("I hope it helped.")

                        state = IDLE
                        print("State:", state)
                        continue

                    detected_emotions = [
                    emotion
                    for emotion, keywords in emotion_keywords.items()
                    if any(keyword in words for keyword in keywords)
                ]

                    if len(detected_emotions) == 1:

                        emotion = detected_emotions[0]

                        # Identify the corresponding object
                        target_object = emotion_to_object[emotion]

                        print("Detected emotion:", emotion)
                        print("Target object:", target_object)

                        respond(emotion_responses[emotion])

                        state = WAIT_EMOTION
                        print("State:", state)
                        print("Listening for your next emotion...")

                    elif len(detected_emotions) > 1:
                        respond(
                            "I heard more than one emotion. "
                            "Which one are you feeling right now?"
                        )

                    else:
                        print("No emotion detected. Continue listening.")

except KeyboardInterrupt:
    print("\nProgram stopped.")
