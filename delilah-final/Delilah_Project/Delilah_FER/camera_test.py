
import cv2

# Open the default webcam
camera = cv2.VideoCapture(0)

# Check if the camera is accessible
if not camera.isOpened():
    print("Error: Cannot access camera.")
    exit()

print("Camera started successfully.")
print("Press Q to close the camera.")

while True:

    # Capture a video frame
    ret, frame = camera.read()

    if not ret:
        print("Error: Cannot capture frame.")
        break

    # Mirror the image
    frame = cv2.flip(frame, 1)

    # Display live video
    cv2.imshow("Delilah Camera Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release camera resources
camera.release()
cv2.destroyAllWindows()

print("Camera test completed.")

