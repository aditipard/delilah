
import cv2
import time
from deepface import DeepFace

# Configuration
ANALYSIS_INTERVAL = 0.5

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access camera.")
    exit()

# Initialize variables
emotion = "Analyzing..."
confidence = 0.0
last_analysis = 0
inference_time = 0.0

print("Real-time expression recognition started.")
print("Press Q to exit.")

try:
    while True:

        ret, frame = camera.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        current_time = time.monotonic()

        if len(faces) > 0:

            # Select largest detected face
            x, y, w, h = max(
                faces, key=lambda f: f[2] * f[3]
            )

            # Analyze expression every 0.5 seconds
            if current_time - last_analysis >= ANALYSIS_INTERVAL:

                face = frame[y:y+h, x:x+w].copy()

                start = time.perf_counter()

                result = DeepFace.analyze(
                    img_path=face,
                    actions=["emotion"],
                    detector_backend="skip",
                    enforce_detection=False
                )

                inference_time = time.perf_counter() - start

                emotion = result[0]["dominant_emotion"]
                confidence = result[0]["emotion"][emotion]

                last_analysis = time.monotonic()

                print(
                    f"{emotion}: {confidence:.2f}% | "
                    f"Inference: {inference_time * 1000:.1f} ms"
                )

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Display expression and score
            label = f"{emotion}: {confidence:.1f}%"

            cv2.putText(
                frame,
                label,
                (x, max(25, y-10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        else:
            emotion = "Analyzing..."
            confidence = 0.0
            last_analysis = 0

            cv2.putText(
                frame,
                "No face detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow("Delilah Live Expression Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Expression recognition stopped.")
