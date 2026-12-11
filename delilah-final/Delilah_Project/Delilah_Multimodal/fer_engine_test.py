import cv2
import time

from fer_engine import FEREngine

# ==================================================
# 1. INITIALIZE FER ENGINE
# ==================================================

fer = FEREngine()

# ==================================================
# 2. INITIALIZE CAMERA
# ==================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera.")

last_analysis = 0

result = None

print("FER engine test started.")
print("Press Q to exit.")

# ==================================================
# 3. MAIN LOOP
# ==================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        frame = cv2.flip(frame, 1)

        display = frame.copy()

        current_time = time.perf_counter()

        # Analyze every 0.2 seconds
        if (
            current_time - last_analysis
            >= fer.analysis_interval
        ):

            last_analysis = current_time

            result = fer.analyze_frame(frame)

            print(
                f"Raw: {result['raw_emotion']:12s} "
                f"({result['raw_confidence'] * 100:6.2f}%) | "
                f"Stable: {result['stable_emotion']:18s} "
                f"({result['stable_confidence'] * 100:6.2f}%) | "
                f"Inference: {result['inference_time']:.2f} ms"
            )

        if result is not None:

            # Determine display color
            accepted = (
                result["stable_emotion"]
                in fer.confidence_thresholds
            )

            color = (
                (0, 255, 0)
                if accepted
                else (0, 165, 255)
            )

            # Draw face bounding box
            if result["face_box"] is not None:

                x, y, w, h = result["face_box"]

                cv2.rectangle(
                    display,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

            # Raw prediction
            cv2.putText(
                display,
                f"Raw: {result['raw_emotion']} "
                f"({result['raw_confidence'] * 100:.1f}%)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            # Stabilized prediction
            cv2.putText(
                display,
                f"Stable: {result['stable_emotion']}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2
            )

            # Averaged score
            cv2.putText(
                display,
                f"Score: "
                f"{result['stable_confidence'] * 100:.1f}%",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            # Number of collected samples
            cv2.putText(
                display,
                f"Samples: "
                f"{result['samples']}/{fer.window_size}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

        cv2.imshow("Delilah - FER Engine Test", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()

    cv2.destroyAllWindows()

    print("Camera released.")