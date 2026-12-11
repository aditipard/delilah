import cv2

CAMERA_INDEX = 2

# Initialize camera using Linux V4L2 backend
cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_V4L2
)

if not cap.isOpened():

    print("ERROR: Cannot open camera.")

    cap.release()

    raise SystemExit(1)

print("Camera opened successfully.")

print("Camera index:", CAMERA_INDEX)

print("Resolution:",
      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

print("Reported FPS:",
      cap.get(cv2.CAP_PROP_FPS))

print("Press Q to exit.")

try:

    while True:

        ret, frame = cap.read()

        if not ret:

            print("ERROR: Cannot capture frame.")

            break

        frame = cv2.flip(frame, 1)

        cv2.putText(
            frame,
            "Delilah - External USB Camera",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Beelink Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break

finally:

    cap.release()

    cv2.destroyAllWindows()

    print("Camera released.")
    