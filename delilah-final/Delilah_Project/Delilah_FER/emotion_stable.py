
import cv2
import time
import numpy as np
from collections import deque
from deepface import DeepFace


# ==================================================
# 1. CONFIGURATION
# ==================================================

ANALYSIS_INTERVAL = 0.2
WINDOW_SIZE = 5

CONFIDENCE_THRESHOLDS = {
    "happy": 60.0,
    "sad": 35.0,
    "angry": 35.0,
    "neutral": 80.0
}

# Supported expression mapping
EMOTION_MAPPING = {
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "neutral": "bored"
}

# Emotion-to-object mapping
OBJECT_MAPPING = {
    "happy": "flower",
    "sad": "tissue",
    "angry": "candy",
    "bored": "toy"
}

# Store the last 5 predictions
history = deque(maxlen=WINDOW_SIZE)


# ==================================================
# 2. FACE DETECTOR AND CAMERA INITIALIZATION
# ==================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access camera.")
    exit()


# ==================================================
# 3. INITIALIZE VARIABLES
# ==================================================

last_analysis = 0

raw_emotion = "Analyzing"
raw_score = 0.0

stable_emotion = "Collecting samples"
stable_score = 0.0

target_object = None

print("Delilah stable expression recognition started.")
print("Press Q to exit.")


# ==================================================
# 4. MAIN LOOP
# ==================================================

try:
    while True:

        # ------------------------------------------
        # 4.1 Capture and preprocess video frame
        # ------------------------------------------

        ret, frame = camera.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        current_time = time.monotonic()

        # Continue only when one face is detected
        if len(faces) == 1:

            x, y, w, h = faces[0]

            # --------------------------------------
            # 4.2 Facial expression classification
            # --------------------------------------

            if current_time - last_analysis >= ANALYSIS_INTERVAL:

                face = frame[y:y+h, x:x+w].copy()

                result = DeepFace.analyze(
                    img_path=face,
                    actions=["emotion"],
                    detector_backend="skip",
                    enforce_detection=False
                )

                scores = result[0]["emotion"]

                raw_emotion = result[0]["dominant_emotion"]
                raw_score = scores[raw_emotion]

                # Store all seven expression scores
                history.append(scores.copy())

                last_analysis = time.monotonic()

                # ----------------------------------
                # 4.3 Temporal averaging
                # ----------------------------------

                if len(history) == WINDOW_SIZE:

                    average_scores = {
                        label: np.mean([
                            sample[label]
                            for sample in history
                        ])
                        for label in scores
                    }

                    # Find dominant averaged expression
                    dominant = max(
                        average_scores,
                        key=average_scores.get
                    )

                    stable_score = average_scores[dominant]

                    # ------------------------------
                    # 4.4 Filter and classify
                    # ------------------------------

                    # Reject unsupported expressions
                    if dominant not in EMOTION_MAPPING:
                        stable_emotion = "Ignored"
                        target_object = None

                    # Apply expression-specific threshold
                    elif stable_score < CONFIDENCE_THRESHOLDS[dominant]:
                        stable_emotion = "Uncertain"
                        target_object = None

                    # Accept supported predictions
                    else:
                        stable_emotion = EMOTION_MAPPING[dominant]
                        target_object = OBJECT_MAPPING[stable_emotion]

                else:
                    stable_emotion = "Collecting samples"
                    stable_score = 0.0
                    target_object = None

                # ----------------------------------
                # 4.5 Terminal output
                # ----------------------------------

                print(
                    f"Raw: {raw_emotion} ({raw_score:.1f}%) | "
                    f"Stable: {stable_emotion} ({stable_score:.1f}%) | "
                    f"Object: {target_object}"
                )

            # --------------------------------------
            # 4.6 Bounding box visualization
            # --------------------------------------

            # Green: accepted prediction
            # Orange: uncertain or ignored prediction
            if target_object is not None:
                color = (0, 255, 0)
            else:
                color = (0, 165, 255)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # --------------------------------------
            # 4.7 Display classification results
            # --------------------------------------

            cv2.putText(
                frame,
                f"Raw: {raw_emotion} {raw_score:.1f}%",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Stable: {stable_emotion} {stable_score:.1f}%",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Target object: {target_object}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Samples: {len(history)}/{WINDOW_SIZE}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # ------------------------------------------
        # 4.8 No face or multiple faces detected
        # ------------------------------------------

        else:

            # Reset prediction history
            history.clear()

            raw_emotion = "Analyzing"
            raw_score = 0.0

            stable_emotion = "Collecting samples"
            stable_score = 0.0

            target_object = None
            last_analysis = 0

            message = (
                "No face detected"
                if len(faces) == 0
                else "Multiple faces detected"
            )

            cv2.putText(
                frame,
                message,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ------------------------------------------
        # 4.9 Display camera window
        # ------------------------------------------

        cv2.imshow(
            "Delilah Stable Emotion Recognition",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# ==================================================
# 5. CLEANUP
# ==================================================

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Expression recognition stopped.")
