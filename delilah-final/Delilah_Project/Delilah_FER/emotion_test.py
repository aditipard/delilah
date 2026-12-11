
import cv2
from deepface import DeepFace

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

print("Press SPACE to analyze your expression.")
print("Press Q to exit.")

while True:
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

    display = frame.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(
            display,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    cv2.imshow("Delilah Emotion Test", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == 32:

        if len(faces) == 0:
            print("No face detected.")
            continue

        # Select the largest detected face
        x, y, w, h = max(
            faces, key=lambda f: f[2] * f[3]
        )

        # Crop the face from the original frame
        face = frame[y:y+h, x:x+w].copy()

        print("\nAnalyzing facial expression...")

        result = DeepFace.analyze(
            img_path=face,
            actions=["emotion"],
            detector_backend="skip",
            enforce_detection=False
        )

        emotion = result[0]["dominant_emotion"]
        scores = result[0]["emotion"]

        print("Detected expression:", emotion)
        print("\nExpression scores:")

        for label, score in scores.items():
            print(f"{label}: {score:.2f}%")

camera.release()
cv2.destroyAllWindows()
