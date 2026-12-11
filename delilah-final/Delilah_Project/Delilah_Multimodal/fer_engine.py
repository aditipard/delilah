import cv2
import time
import numpy as np
import urllib.request

from collections import deque, Counter
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer


class FEREngine:

    # ==================================================
    # 1. INITIALIZATION
    # ==================================================

    def __init__(self):

        self.model_name = "enet_b0_8_best_afew"

        self.analysis_interval = 0.2

        self.window_size = 5

        self.emotion_labels = [
            "Anger",
            "Contempt",
            "Disgust",
            "Fear",
            "Happiness",
            "Neutral",
            "Sadness",
            "Surprise"
        ]

        self.confidence_thresholds = {
            "Happiness": 0.50,
            "Sadness": 0.50,
            "Anger": 0.50,
            "Neutral": 0.50
        }

        # Load pretrained model
        print("Loading HSEmotion model...")

        self.fer = HSEmotionRecognizer(
            model_name=self.model_name
        )

        print("HSEmotion model loaded successfully.")

        # Initialize face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

        if self.face_cascade.empty():
            raise RuntimeError(
                "Failed to load face detector."
            )

        # Initialize temporal averaging history
        self.prediction_history = deque(
            maxlen=self.window_size
        )

    # ==================================================
    # 2. RESET PREDICTION HISTORY
    # ==================================================

    def reset(self):

        self.prediction_history.clear()

    # ==================================================
    # 3. ANALYZE A SINGLE FRAME
    # ==================================================

    def analyze_frame(self, frame):

        # Convert frame to grayscale for face detection
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # ==============================================
        # NO FACE DETECTED
        # ==============================================

        if len(faces) == 0:

            self.reset()

            return {
                "raw_emotion": "No face",
                "raw_confidence": 0.0,
                "stable_emotion": "No face",
                "stable_confidence": 0.0,
                "inference_time": 0.0,
                "samples": 0,
                "face_box": None
            }

        # ==============================================
        # MULTIPLE FACES DETECTED
        # ==============================================

        if len(faces) > 1:

            self.reset()

            return {
                "raw_emotion": "Multiple faces",
                "raw_confidence": 0.0,
                "stable_emotion": "Multiple faces",
                "stable_confidence": 0.0,
                "inference_time": 0.0,
                "samples": 0,
                "face_box": None
            }

        # ==============================================
        # CROP THE DETECTED FACE
        # ==============================================

        x, y, w, h = faces[0]

        face_img = frame[y:y+h, x:x+w]

        face_rgb = cv2.cvtColor(
            face_img,
            cv2.COLOR_BGR2RGB
        )

        # ==============================================
        # RAW HSEMOTION PREDICTION
        # ==============================================

        start = time.perf_counter()

        raw_emotion, scores = self.fer.predict_emotions(
            face_rgb,
            logits=False
        )

        inference_time = (
            time.perf_counter() - start
        ) * 1000

        scores = np.asarray(scores).flatten()

        raw_confidence = float(np.max(scores))

        # ==============================================
        # CUSTOM TEMPORAL AVERAGING
        # ==============================================

        self.prediction_history.append(scores.copy())

        average_scores = np.mean(
            self.prediction_history,
            axis=0
        )

        best_index = int(np.argmax(average_scores))

        candidate = self.emotion_labels[best_index]

        stable_confidence = float(
            average_scores[best_index]
        )

        # ==============================================
        # CONFIDENCE VALIDATION
        # ==============================================

        if len(self.prediction_history) < self.window_size:

            stable_emotion = "Collecting samples"

        elif candidate not in self.confidence_thresholds:

            stable_emotion = "Unsupported"

        elif (
            stable_confidence
            < self.confidence_thresholds[candidate]
        ):

            stable_emotion = "Uncertain"

        else:

            stable_emotion = candidate

        # ==============================================
        # RETURN PREDICTION RESULTS
        # ==============================================

        return {
            "raw_emotion": raw_emotion,
            "raw_confidence": raw_confidence,
            "stable_emotion": stable_emotion,
            "stable_confidence": stable_confidence,
            "inference_time": inference_time,
            "samples": len(self.prediction_history),
            "face_box": (int(x), int(y), int(w), int(h)),
            "raw_scores": scores.tolist(),
            "average_scores": average_scores.tolist()
        }


    # ==================================================
    # 4. THREE-SECOND FACIAL OBSERVATION
    # ==================================================

    def observe(self, duration=3.0, camera_index=0,
                show_preview=True):

        # Observation configuration
        minimum_accepted = 5
        minimum_vote_ratio = 0.60

        # Reset history from previous conversations
        self.reset()

        # Initialize prediction storage
        raw_predictions = []
        stable_predictions = []
        accepted_predictions = []

        no_face_count = 0
        multiple_face_count = 0

        # Open camera
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():

            cap.release()

            print("Cannot open camera.")

            return {
                "emotion": "Uncertain",
                "reason": "Camera unavailable",
                "vote_ratio": 0.0
            }

        print("\n========================================")
        print("Starting facial observation...")
        print(f"Observation duration: {duration} seconds")
        print("========================================")

        start_time = time.perf_counter()

        last_analysis = float("-inf")

        result = None

        cancelled = False
        camera_failed = False

        # ==============================================
        # COLLECT PREDICTIONS
        # ==============================================

        try:

            while True:

                current_time = time.perf_counter()

                elapsed = current_time - start_time

                if elapsed >= duration:
                    break

                ret, frame = cap.read()

                if not ret:

                    print("Failed to capture frame.")

                    camera_failed = True

                    break

                frame = cv2.flip(frame, 1)

                display = frame.copy()

                current_time = time.perf_counter()

                elapsed = current_time - start_time

                if elapsed >= duration:
                    break

                remaining = max(0.0, duration - elapsed)

                # Analyze every 0.2 seconds
                if (
                    current_time - last_analysis
                    >= self.analysis_interval
                ):

                    last_analysis = current_time

                    result = self.analyze_frame(frame)

                    raw = result["raw_emotion"]

                    stable = result["stable_emotion"]

                    # Count missing or ambiguous faces
                    if raw == "No face":

                        no_face_count += 1

                    elif raw == "Multiple faces":

                        multiple_face_count += 1

                    else:

                        raw_predictions.append(raw)

                    # Store completed stabilized predictions
                    if stable not in [
                        "Collecting samples",
                        "No face",
                        "Multiple faces"
                    ]:

                        stable_predictions.append(stable)

                    # Store accepted predictions
                    if stable in self.confidence_thresholds:

                        accepted_predictions.append(stable)

                    # Print intermediate results
                    print(
                        f"Time: {elapsed:.2f}s | "
                        f"Raw: {raw:15s} | "
                        f"Stable: {stable:18s} | "
                        f"Score: "
                        f"{result['stable_confidence'] * 100:.1f}%"
                    )

                # ======================================
                # CAMERA PREVIEW
                # ======================================

                if show_preview:

                    if result is not None:

                        stable = result["stable_emotion"]

                        accepted = (
                            stable
                            in self.confidence_thresholds
                        )

                        color = (
                            (0, 255, 0)
                            if accepted
                            else (0, 165, 255)
                        )

                        if result["face_box"] is not None:

                            x, y, w, h = result["face_box"]

                            cv2.rectangle(
                                display,
                                (x, y),
                                (x + w, y + h),
                                color,
                                2
                            )

                        cv2.putText(
                            display,
                            f"Raw: {result['raw_emotion']}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2
                        )

                        cv2.putText(
                            display,
                            f"Stable: {stable}",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )

                        cv2.putText(
                            display,
                            f"Score: "
                            f"{result['stable_confidence'] * 100:.1f}%",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )

                    # Display countdown
                    cv2.putText(
                        display,
                        f"Time remaining: {remaining:.1f}s",
                        (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                    cv2.imshow(
                        "Delilah - Facial Observation",
                        display
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):

                        cancelled = True

                        break

        finally:

            cap.release()

            if show_preview:
                cv2.destroyAllWindows()

            self.reset()

        # ==============================================
        # MAJORITY VOTING
        # ==============================================

        raw_counts = Counter(raw_predictions)

        stable_counts = Counter(stable_predictions)

        accepted_counts = Counter(accepted_predictions)

        total_completed = len(stable_predictions)

        total_accepted = len(accepted_predictions)

        final_emotion = "Uncertain"

        dominant_emotion = None

        vote_ratio = 0.0

        reason = "Insufficient accepted predictions"

        if total_accepted > 0 and total_completed > 0:

            dominant_emotion, dominant_count = (
                accepted_counts.most_common(1)[0]
            )

            vote_ratio = dominant_count / total_completed

        if cancelled:

            reason = "Observation cancelled"

        elif camera_failed:

            reason = "Camera capture failed"

        elif total_accepted >= minimum_accepted:

            if vote_ratio >= minimum_vote_ratio:

                final_emotion = dominant_emotion

                reason = "Majority voting accepted"

            else:

                reason = "Insufficient voting agreement"

        # ==============================================
        # PRINT OBSERVATION SUMMARY
        # ==============================================

        print("\n========================================")
        print("FACIAL OBSERVATION SUMMARY")
        print("========================================")

        print("\nRaw prediction counts:")

        for emotion, count in raw_counts.items():

            print(f"  {emotion}: {count}")

        print("\nStabilized prediction counts:")

        for emotion, count in stable_counts.items():

            print(f"  {emotion}: {count}")

        print(f"\nTotal raw predictions: "
              f"{len(raw_predictions)}")

        print(f"Completed stabilized predictions: "
              f"{total_completed}")

        print(f"Accepted stabilized predictions: "
              f"{total_accepted}")

        print(f"No face samples: {no_face_count}")

        print(f"Multiple face samples: {multiple_face_count}")

        print(f"Dominant expression: {dominant_emotion}")

        print(f"Voting agreement: {vote_ratio * 100:.2f}%")

        print(f"Final facial expression: {final_emotion}")

        print(f"Decision reason: {reason}")

        print("========================================\n")

        # ==============================================
        # RETURN RESULTS
        # ==============================================

        return {
            "emotion": final_emotion,
            "dominant_emotion": dominant_emotion,
            "vote_ratio": vote_ratio,
            "reason": reason,
            "raw_counts": dict(raw_counts),
            "stable_counts": dict(stable_counts),
            "accepted_counts": dict(accepted_counts),
            "total_raw": len(raw_predictions),
            "total_completed": total_completed,
            "total_accepted": total_accepted,
            "no_face_count": no_face_count,
            "multiple_face_count": multiple_face_count
        }  