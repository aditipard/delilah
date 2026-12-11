
# Don't Lie to Delilah — Audio Module

## Project Overview

Delilah is an interactive robotic system developed for the
Foundation of Robotics course at NYU Tandon School of Engineering.

The audio module enables users to interact with the robot through
voice commands, communicate their emotions, and request
corresponding physical objects.

## Features

- Offline speech recognition using Vosk
- Wake-word detection
- Female text-to-speech voice
- Continuous conversation mode
- Keyword-based emotion classification
- Expanded emotion vocabulary
- Emotion-to-object mapping
- Conversational and empathetic responses
- Finite state machine for conversation management
- Microphone input disabled during robot speech

## System Architecture

User Speech
    ↓
Microphone (SoundDevice)
    ↓
Speech Recognition (Vosk)
    ↓
Wake-Word Detection
    ↓
Conversation State Machine
    ↓
Emotion Classification
    ↓
Emotion-to-Object Mapping
    ↓
Spoken Response (pyttsx3)
    ↓
ROS 2 Communication (Planned)

## Recognized Emotion Keywords

| Emotion | Keywords | Target Object |
|---|---|---|
| Happy | happy, joyful, delighted, excited, cheerful, glad, happiness, joy | flower |
| Sad | sad, depressed, unhappy, lonely, miserable, upset, sadness | tissue |
| Angry | angry, mad, furious, frustrated, annoyed, irritated, anger | candy |
| Bored | bored, boredom, uninterested, restless | toy |

## Conversation Commands

- "Hey Delilah" or "Delilah": Activate conversation mode.
- "Goodbye" or "Bye": Return to idle mode.
- Emotion keywords: Select the corresponding target object.

Once activated, Delilah remains in conversation mode until
the user ends the conversation.

## Software Requirements

- Python
- Vosk
- SoundDevice
- NumPy
- pyttsx3

## Installation

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate the environment on Linux:

```bash
source .venv/bin/activate
```

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

## Pretrained Speech Recognition Model

Download the following Vosk model:

vosk-model-small-en-us-0.15

https://alphacephei.com/vosk/models

Extract the model into the Delilah_Audio project folder.

The pretrained model and virtual environment are excluded
from the GitHub repository.

## Usage

Run the current audio module:

```bash
python delilah_v2.py
```

Say "Hey Delilah" to activate the robot.

Example conversation:

User: Hey Delilah!

Delilah: Hey there! How are you feeling today?

User: I am feeling joyful.

Delilah: That's wonderful! I'm glad you're having a good day.
Let me get you a flower.

User: I changed my mind. I'm feeling sad.

Delilah: I'm sorry you're feeling this way. I'm here for you.
Let me get you a tissue.

User: Goodbye.

Delilah: Talk to you later!

## Development Files

| File | Description |
|---|---|
| mic_test.py | Microphone recording and playback |
| speech_test.py | Continuous speech-to-text recognition |
| wake_word.py | Wake-word detection |
| tts_test.py | Text-to-speech testing |
| voice_test.py | Voice selection and testing |
| delilah_interactive.py | Integrated wake-word and speech response |
| delilah_emotion.py | Emotion classification and state management |
| delilah_mapping.py | Emotion-to-object mapping |
| delilah_v2.py | Enhanced continuous conversation module |
| requirements.txt | Python dependencies |

## Current Development Status

- [x] Microphone and speaker testing
- [x] Live speech recognition
- [x] Wake-word detection
- [x] Text-to-speech integration
- [x] Emotion classification
- [x] Emotion-to-object mapping
- [x] Female voice integration
- [x] Expanded emotion vocabulary
- [x] Continuous conversation
- [ ] Linux deployment
- [ ] External audio hardware testing
- [ ] ROS 2 integration
- [ ] Computer vision integration
- [ ] Motion planning integration

## Current Limitations

- Emotion classification is based on predefined keywords.
- Negation and complex sentence context are not yet handled.
- Conversation mode does not currently have an inactivity timeout.
- Microsoft Zira is a Windows-specific voice.
- Audio device indices may differ between computers.
- Linux compatibility has not yet been tested.
- Physical object retrieval is not yet integrated.

## Future Improvements

- Randomized conversational responses
- Negation and context handling
- Conversation timeout and cancellation
- Linux-compatible female voice
- ROS 2 target-object publisher
- Integration with the physical LeKiwi robot

## Development Environment

Initial development and testing:

- Windows
- Visual Studio Code
- Python 3.14.7
- Vosk pretrained English model
- Internal laptop microphone and speakers

Target deployment:

- Beelink MINI S
- Linux
- External microphone and speaker
- ROS 2
- LeKiwi robotic platform

## Academic Project

Foundation of Robotics (ROB-GY 6003)

NYU Tandon School of Engineering

Fall 2026


---

## Phase 3: ROS 2 Integration

Completed: December 4, 2026

### Overview

The Delilah audio module has been integrated with ROS 2 Jazzy
to communicate with the object recognition module.

When a supported emotion is recognized, the audio module
automatically publishes the corresponding target object.

### Python Environment Compatibility

The audio module and ROS 2 use different Python versions:

- Audio module: Conda Python 3.14.7
- ROS 2 Jazzy: System Python 3.12.3

Directly importing rclpy into the Conda environment was
unsuccessful. A separate ROS 2 publisher bridge was implemented
to preserve the existing working audio environment.

### New Files

| File | Description |
|---|---|
| delilah_ros.py | Integrated audio and ROS 2 program |
| ros_publisher.py | Standalone ROS 2 publisher bridge |

The original delilah_linux.py remains unchanged as a
standalone audio backup.

### System Architecture

Human Speech
    |
    v
Speech Recognition (Vosk)
    |
    v
Emotion Classification
    |
    v
Emotion-to-Object Mapping
    |
    v
delilah_ros.py (Python 3.14)
    |
    v
ros_publisher.py (Python 3.12)
    |
    v
ROS 2 Topic: /target_object
    |
    v
Object Recognition Module
    |
    v
Motion Planning Module

### ROS 2 Communication Interface

| Parameter | Configuration |
|---|---|
| ROS 2 Distribution | Jazzy |
| Publisher Node | /delilah_audio |
| Topic | /target_object |
| Message Type | std_msgs/msg/String |
| Queue Depth | 10 |
| Publishing Frequency | Once per recognized emotion |

### Emotion-to-Object Mapping

| Emotion | Published Message |
|---|---|
| Happy | flower |
| Sad | tissue |
| Angry | candy |
| Bored | toy |

### Running the Integrated Audio Module

Activate the audio environment:

```bash
conda activate delilah_audio
cd ~/Delilah_Project/Delilah_Audio
env -u PYTHONPATH python delilah_ros.py
```

Say "Delilah" to activate the conversation.

State an emotion to publish the corresponding target object.

Say "goodbye", "bye", or "thanks" to return to idle mode.

The ROS 2 publisher bridge is launched automatically.
There is no need to run ros_publisher.py separately.

### Monitoring Published Messages

In a separate ROS 2 terminal:

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic echo /target_object std_msgs/msg/String
```

### Testing the Standalone Publisher

```bash
source /opt/ros/jazzy/setup.bash

/usr/bin/python3 ros_publisher.py flower
/usr/bin/python3 ros_publisher.py tissue
/usr/bin/python3 ros_publisher.py candy
/usr/bin/python3 ros_publisher.py toy
```

A subscriber must be running before publishing.

### Teammate Integration

The object recognition module should subscribe to
/target_object using std_msgs/msg/String.

Example subscriber initialization:

```python
from std_msgs.msg import String

self.target_object = None

self.target_subscription = self.create_subscription(
    String,
    "/target_object",
    self.target_callback,
    10
)
```

Example callback:

```python
def target_callback(self, msg):
    self.target_object = msg.data

    self.get_logger().info(
        f"Received target object: {self.target_object}"
    )
```

The received string can be used to select the requested
object in the object recognition algorithm.

The subscriber can also be tested independently:

```bash
ros2 topic pub --once /target_object std_msgs/msg/String "{data: 'flower'}"
```

### Test Results

| Test | Result |
|---|---|
| ROS 2 system Python compatibility | Passed |
| Manual ROS 2 publishing and subscribing | Passed |
| Standalone Python publisher | Passed |
| Four target object messages | Passed |
| Integrated audio-to-ROS 2 communication | Passed |
| Extended edge-case testing | Deferred |
| Object recognition module integration | Pending |
| Motion planning module integration | Pending |

### Current Limitations

- Negation handling is not implemented.
- The publisher waits up to five seconds for a subscriber.
- Failed publishing requests are not automatically retried.
- Overlapping retrieval requests are not managed.
- Object retrieval confirmation is not implemented.
- Facial expression recognition remains a separate module.
- Full teammate integration has not yet been tested.

### Future Development

- Complete object recognition integration.
- Complete motion planning integration.
- Implement retrieval status feedback.
- Improve emotion classification reliability.
- Improve Linux text-to-speech voice quality.
- Integrate facial expression recognition if required.

---

---

## Phase 3B: Piper Voice Enhancement

Date: December 4, 2026

### Overview

The eSpeak NG text-to-speech engine was replaced with Piper
for more natural, live, offline speech synthesis.

### Voice Configuration

- TTS Engine: Piper
- Voice: en_US-hfc_female-medium
- Language: American English
- Model format: ONNX
- Synthesis: CPU-based
- Model loading: Once at program startup

### Python Environments

| Environment | Python | Purpose |
|---|---|---|
| delilah_audio | 3.14.7 | Speech recognition and conversation |
| delilah_tts | 3.12 | Piper speech synthesis |
| System Python | 3.12.3 | ROS 2 publishing |

### New Files

| File | Purpose |
|---|---|
| delilah_piper.py | Main integrated audio program |
| piper_voice.py | Persistent Piper voice engine |
| piper_test.py | Voice synthesis and performance testing |

The previous delilah_ros.py remains available as a backup.

### Piper Installation

```bash
conda create -n delilah_tts python=3.12 pip -y
conda activate delilah_tts
env -u PYTHONPATH python -m pip install piper-tts
```

Download the voice model:

```bash
cd ~/Delilah_Project/Delilah_Audio
mkdir -p piper_voices
cd piper_voices
env -u PYTHONPATH python -m piper.download_voices en_US-hfc_female-medium
```

### Running Delilah

The main audio program is now delilah_piper.py.

```bash
conda activate delilah_audio
cd ~/Delilah_Project/Delilah_Audio
env -u PYTHONPATH python delilah_piper.py
```

The program automatically launches the persistent Piper
voice engine and ROS 2 publisher when required.

### Performance Results

Measured on the Beelink MINI S:

| Measurement | Result |
|---|---|
| Model loading time | 736 ms |
| Average synthesis time | 190 ms |
| Minimum synthesis time | 106 ms |
| Maximum synthesis time | 305 ms |
| Successful synthesis tests | 9/9 |

Synthesis measurements exclude speaker playback time.

### Additional Improvements

- Natural female voice.
- Dynamic speech synthesis.
- Persistent voice model.
- Automatic temporary audio file cleanup.
- Microphone feedback prevention.
- Added "thank you" as a conversation termination phrase.
- Improved subprocess shutdown handling.

### ROS 2 Communication

The existing ROS 2 interface remains unchanged:

- Topic: /target_object
- Message type: std_msgs/msg/String
- Supported objects: flower, tissue, candy, toy

No changes are required to the object recognition subscriber.

### Remaining Tasks

- Verify operation without internet access.
- Complete teammate integration.
- Complete edge-case testing.
- Evaluate performance with all robotic modules running.

---