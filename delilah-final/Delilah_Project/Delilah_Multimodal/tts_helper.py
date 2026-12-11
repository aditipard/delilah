import sys
import pyttsx3


def speak(message):

    engine = pyttsx3.init()

    voices = engine.getProperty("voices")

    # Select Microsoft Zira female voice
    for voice in voices:

        if "zira" in voice.name.lower():

            engine.setProperty("voice", voice.id)

            break

    # Voice configuration
    engine.setProperty("rate", 150)

    engine.setProperty("volume", 1.0)

    # Speak the message
    engine.say(message)

    engine.runAndWait()

    engine.stop()


if __name__ == "__main__":

    if len(sys.argv) > 1:

        message = " ".join(sys.argv[1:])

        speak(message)