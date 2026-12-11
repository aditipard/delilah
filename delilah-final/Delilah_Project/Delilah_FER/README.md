
# Delilah Facial Expression Recognition (FER)

## 1. Project Overview

Delilah_FER is a facial expression recognition module developed
for the Foundation of Robotics final project at NYU Tandon
School of Engineering.

The module uses a webcam, OpenCV, and a pretrained DeepFace
convolutional neural network (CNN) to classify facial expressions
and associate them with predefined target objects.

The module is developed independently of Delilah_Audio and
will later be integrated into the robotic system.

## 2. Features

- Real-time webcam image acquisition
- Haar Cascade face detection
- Pretrained CNN-based facial expression classification
- ONNX Runtime inference
- Temporal averaging for prediction stability
- Expression-specific confidence thresholds
- Four-emotion classification
- Emotion-to-object mapping
- Rejection of unsupported expressions
- Prediction reset when no face or multiple faces are detected

## 3. Methodology

The facial expression recognition pipeline consists of:

1. Capture live video using OpenCV.
2. Convert each frame to grayscale for face detection.
3. Detect the face using a pretrained Haar Cascade classifier.
4. Crop the detected face.
5. Perform facial expression classification using DeepFace.
6. Store the seven expression scores in a rolling window.
7. Calculate the average score for each expression.
8. Apply expression-specific thresholds.
9. Map the accepted expression to a target object.

## 4. Emotion-to-Object Mapping

| DeepFace Expression | Delilah Emotion | Target Object |
|---------------------|-----------------|---------------|
| Happy               | Happy           | Flower        |
| Sad                 | Sad             | Tissue        |
| Angry               | Angry           | Candy         |
| Neutral             | Bored           | Toy           |
| Fear                | Ignored         | None          |
| Surprise            | Ignored         | None          |
| Disgust             | Ignored         | None          |

Neutral is used as a provisional proxy for boredom in this
prototype. It does not establish that the user is actually bored.

## 5. Model Configuration

| Parameter | Value |
|-----------|-------|
| Analysis interval | 0.2 seconds |
| Rolling window size | 5 predictions |
| Happy threshold | 50% |
| Sad threshold | 35% |
| Angry threshold | 50% |
| Neutral threshold | 50% |
| Inference backend | ONNX Runtime |
| Model weights size | Approximately 5.95 MB |

All seven expression scores are averaged before classification.
Unsupported dominant expressions and predictions below their
respective thresholds do not generate a target object.

## 6. Project Files

| File | Description |
|------|-------------|
| camera_test.py | Webcam functionality test |
| face_detection.py | Haar Cascade face detection |
| emotion_test.py | Single-frame expression classification |
| emotion_live.py | Real-time baseline classification |
| emotion_stable.py | Improved four-emotion classification |
| requirements.txt | Python dependencies |
| .gitignore | Files excluded from version control |

The current working implementation is emotion_stable.py.

## 7. Tested Environment

Development and testing were performed on Windows.

| Software | Version |
|----------|---------|
| Python | 3.14.7 |
| DeepFace | 0.0.105 |
| NumPy | 2.5.5 |
| ONNX Runtime | 1.32.0 |
| OpenCV Contrib | 5.1.0.95 |

## 8. Installation

Create a Python virtual environment:

    python -m venv .venv

Activate the environment on Windows PowerShell:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1

For Linux:

    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

Replace the headless OpenCV package with the GUI-enabled
Contrib version:

    python -m pip uninstall opencv-contrib-python-headless -y
    python -m pip install opencv-contrib-python==5.1.0.95

### OpenCV Compatibility Note

DeepFace and RetinaFace declare the headless OpenCV package
as a dependency. However, the headless package does not
support cv2.imshow().

The GUI-enabled OpenCV Contrib package was used instead.

This produces dependency warnings when running pip check,
but the facial expression recognition module has been
successfully tested with this configuration on Windows.

Linux compatibility has not yet been verified.

The pretrained ONNX model weights are downloaded
automatically during the first classification.

## 9. Running the Program

Run the current working implementation:

    python emotion_stable.py

The camera window displays:

- Raw expression prediction
- Raw expression score
- Stabilized emotion prediction
- Averaged expression score
- Target object
- Number of collected samples

Press Q to exit the program.

## 10. Program Outputs

The two primary output variables are:

- stable_emotion
- target_object

Possible accepted target objects are:

    flower
    tissue
    candy
    toy

These outputs will later be integrated with the audio,
object recognition, and motion planning modules.

## 11. Preliminary Testing Results

Selected sustained expression tests using the baseline model
produced the following score ranges:

| Expression | Observed Score Range |
|------------|----------------------|
| Happy | 76.45-98.50% |
| Sad | 51.30-83.06% |
| Angry | 63.53-99.00% |
| Neutral | 41.05-82.16% |

Initial inference time was approximately 173.7 ms.

Typical subsequent inference times were approximately 4-9 ms
on the development laptop.

Reducing the rolling window from ten to five predictions
and lowering the sadness threshold from 50% to 35%
qualitatively improved sadness detection and responsiveness.

These results represent preliminary prototype testing and
are not formal classification accuracy measurements.

## 12. Known Limitations

- Facial expressions do not necessarily reflect internal
  emotional states.
- Boredom is not directly supported by the pretrained model.
- Sadness may be confused with neutral or other expressions.
- Performance depends on lighting, camera position, and
  facial orientation.
- Expression thresholds require further validation.
- Linux deployment has not yet been tested.
- The module does not currently publish ROS 2 messages.
- Facial predictions should be verbally confirmed before
  initiating robotic object retrieval.

## 13. Future Development

- Integrate with Delilah_Audio.
- Implement verbal confirmation of facial predictions.
- Deploy onto the Beelink mini PC.
- Evaluate inference performance on the Beelink.
- Implement ROS 2 communication.
- Integrate with object recognition and motion planning.
- Perform complete robotic system testing.

## 14. References

DeepFace:
https://github.com/serengil/deepface

OpenCV:
https://opencv.org/

ONNX Runtime:
https://onnxruntime.ai/
