#!/usr/bin/env python
"""Phase 6F live authentication camera view.

Run from the project root with the GUI-enabled .venv:
    python src/phase6f_live_dashboard.py

Camera overlays are intentionally limited to:
  1. Recognized username in a blue face box
  2. Yellow hand box and predicted gesture
  3. Existing passive liveness status
  4. ACCESS GRANTED / ACCESS DENIED

The existing face, liveness, and gesture logic is preserved. No models are trained
or overwritten. The hand box uses MediaPipe Hand Landmarker only for visualization;
the existing BiLSTM remains responsible for gesture classification.

Passive liveness is a research prototype and is not secure against all replay videos.
"""
from __future__ import annotations

import csv
import time
import tempfile
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from phase6e_integrated_authentication import (
    ROOT, REPORT_DIR, CAMERA_INDEX, GESTURES, SEQUENCE_LENGTH, FEATURE_DIM,
    FRAME_INTERVAL, GESTURE_MIN_CONFIDENCE, DEVICE, load_gesture_models,
    make_landmarker, start_face_worker, recognize_face, extract_feature,
    close_worker,
)

WINDOW_NAME = "Live Authentication"
FACE_RECHECK_SECONDS = 2.0
PASSIVE_WINDOW_SECONDS = 5.0
MIN_HEAD_MOTION_RANGE = 0.085
BLINK_CLOSED_EAR = 0.17
BLINK_OPEN_EAR = 0.215

HAND_MODEL_PATH = ROOT / "models" / "gesture" / "hand_landmarker.task"

IDENTITY_GESTURES = {
    "Dakshu": "forward",
    "Hasini": "wave",
    "Meghana": "backward",
    "Raziya": "anticlockwise",
}

# OpenCV uses BGR.
BLUE = (255, 90, 20)
YELLOW = (0, 235, 255)
GREEN = (35, 190, 45)
RED = (30, 30, 235)
WHITE = (245, 245, 245)
AMBER = (0, 170, 255)


def eye_aspect_ratio(landmarks, ids):
    """Compute an approximate eye aspect ratio from FaceLandmarker landmarks."""
    try:
        p = [np.array([landmarks[i].x, landmarks[i].y], dtype=np.float32) for i in ids]
        vertical_1 = np.linalg.norm(p[1] - p[5])
        vertical_2 = np.linalg.norm(p[2] - p[4])
        horizontal = np.linalg.norm(p[0] - p[3])
        if horizontal < 1e-6:
            return None
        return float((vertical_1 + vertical_2) / (2.0 * horizontal))
    except (IndexError, AttributeError, TypeError, ValueError):
        return None


def landmarks_box(landmarks, frame_width, frame_height, margin=12):
    xs = [float(p.x) for p in landmarks]
    ys = [float(p.y) for p in landmarks]
    x1 = max(0, int(min(xs) * frame_width) - margin)
    y1 = max(0, int(min(ys) * frame_height) - margin)
    x2 = min(frame_width - 1, int(max(xs) * frame_width) + margin)
    y2 = min(frame_height - 1, int(max(ys) * frame_height) + margin)
    return x1, y1, x2, y2


def create_hand_landmarker():
    """Create MediaPipe Tasks Hand Landmarker for drawing a box around a visible hand."""
    if not HAND_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Hand Landmarker model is missing.\n"
            f"Expected file: {HAND_MODEL_PATH}\n"
            "Download the official model and save it at that path:\n"
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task"
        )

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_label(frame, text, x, y, color, scale=0.58, thickness=2):
    """Draw a compact filled label; this is used only for the four requested overlays."""
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x = max(4, min(x, frame.shape[1] - text_w - 8))
    y = max(text_h + 8, min(y, frame.shape[0] - baseline - 4))
    cv2.rectangle(
        frame, (x - 4, y - text_h - 7),
        (x + text_w + 4, y + baseline + 3), color, -1
    )
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
        scale, WHITE, thickness, cv2.LINE_AA
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORT_DIR / f"phase6f_live_dashboard_{stamp}.csv"

    feature_extractor = bilstm = face_landmarker = hand_landmarker = worker = cap = None
    report_rows = []

    try:
        print("Loading existing gesture models and FaceNet gallery; no training will occur...")
        feature_extractor, bilstm = load_gesture_models()
        face_landmarker = make_landmarker()
        hand_landmarker = create_hand_landmarker()
        worker = start_face_worker()

        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError(
                "Could not open webcam. Check Windows camera permissions or CAMERA_INDEX."
            )

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print("Live authentication camera started. Press Q or ESC to exit.")
        print("Only username, hand gesture, liveness, and access status are displayed.")
        print("Passive liveness is a prototype heuristic, not secure anti-spoofing.")

        start_clock = time.monotonic()
        last_timestamp_ms = 0
        last_face_check = 0.0

        identity = "Unknown"
        face_status = "NOT_CHECKED"
        face_distance = None
        face_box = None

        liveness_passed = False
        liveness_label = "CHECKING LIVENESS"
        blink_closed_seen = False
        blink_seen = False
        prev_ear = None
        nose_history = deque()

        gesture_features = []
        next_feature_time = 0.0
        predicted_gesture = "--"
        gesture_confidence = 0.0
        gesture_passed = False

        access_status = "ACCESS DENIED"
        access_color = RED

        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Webcam frame unavailable.")

            now = time.monotonic()
            timestamp_ms = max(last_timestamp_ms + 1, int((now - start_clock) * 1000))
            last_timestamp_ms = timestamp_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            # Find a hand box for the requested yellow overlay.
            hand_boxes = []
            if hand_result.hand_landmarks:
                for hand_points in hand_result.hand_landmarks:
                    hand_boxes.append(
                        landmarks_box(hand_points, frame.shape[1], frame.shape[0], margin=18)
                    )

            current_landmarks = None
            nose_value = None
            ear = None

            if face_result.face_landmarks:
                current_landmarks = face_result.face_landmarks[0]

                try:
                    nose_value = float(current_landmarks[1].x)
                    eye_a = float(current_landmarks[33].x)
                    eye_b = float(current_landmarks[263].x)
                    eye_width = abs(eye_b - eye_a)
                    if eye_width > 1e-4:
                        nose_value = (nose_value - (eye_a + eye_b) / 2.0) / eye_width
                    else:
                        nose_value = None
                except (IndexError, AttributeError, TypeError, ValueError):
                    nose_value = None

                ear_left = eye_aspect_ratio(
                    current_landmarks, [33, 160, 158, 133, 153, 144]
                )
                ear_right = eye_aspect_ratio(
                    current_landmarks, [362, 385, 387, 263, 373, 380]
                )
                if ear_left is not None and ear_right is not None:
                    ear = (ear_left + ear_right) / 2.0

                if nose_value is not None and np.isfinite(nose_value):
                    nose_history.append((now, nose_value))
                while nose_history and now - nose_history[0][0] > PASSIVE_WINDOW_SECONDS:
                    nose_history.popleft()

                if ear is not None:
                    if ear < BLINK_CLOSED_EAR:
                        blink_closed_seen = True
                    elif ear > BLINK_OPEN_EAR and blink_closed_seen and prev_ear is not None:
                        blink_seen = True
                        blink_closed_seen = False
                    prev_ear = ear

                if len(nose_history) >= 20:
                    motion_values = [v for _, v in nose_history]
                    natural_head_motion = (
                        max(motion_values) - min(motion_values)
                    ) >= MIN_HEAD_MOTION_RANGE
                else:
                    natural_head_motion = False

                if blink_seen or natural_head_motion:
                    liveness_passed = True
                    liveness_label = "LIVENESS PASSED"
                else:
                    liveness_label = "CHECKING LIVENESS"

                face_box = landmarks_box(
                    current_landmarks, frame.shape[1], frame.shape[0]
                )
            else:
                # Reset face-dependent state when the face leaves the camera.
                liveness_passed = False
                liveness_label = "NO FACE DETECTED"
                face_box = None
                nose_history.clear()
                blink_closed_seen = False
                blink_seen = False
                prev_ear = None
                gesture_features.clear()
                identity = "Unknown"
                face_status = "NO_FACE"
                face_distance = None
                predicted_gesture = "--"
                gesture_confidence = 0.0
                gesture_passed = False
                access_status = "ACCESS DENIED"
                access_color = RED

            # Periodically recognize the face using the existing FaceNet gallery.
            if current_landmarks is not None and now - last_face_check >= FACE_RECHECK_SECONDS:
                last_face_check = now
                try:
                    face_result_data = recognize_face(
                        worker, frame, tempfile.gettempdir()
                    )
                    face_status = str(face_result_data.get("status", "UNKNOWN"))
                    face_distance = face_result_data.get("distance")
                    if (
                        face_status == "MATCH"
                        and face_result_data.get("identity") in IDENTITY_GESTURES
                    ):
                        identity = str(face_result_data["identity"])
                    else:
                        identity = "Unknown"
                        access_status = "ACCESS DENIED"
                        access_color = RED
                        gesture_features.clear()
                except Exception as exc:
                    face_status = "ERROR"
                    identity = "Unknown"
                    access_status = "ACCESS DENIED"
                    access_color = RED
                    print("Face recognition warning:", exc)

            # Collect features only after liveness and registered-face checks pass.
            if (
                current_landmarks is not None
                and liveness_passed
                and face_status == "MATCH"
                and identity in IDENTITY_GESTURES
                and now >= next_feature_time
            ):
                try:
                    gesture_features.append(extract_feature(frame, feature_extractor))
                    next_feature_time = now + FRAME_INTERVAL
                except Exception as exc:
                    print("Gesture feature warning:", exc)
                    gesture_features.clear()

            if len(gesture_features) >= SEQUENCE_LENGTH:
                sequence = np.stack(gesture_features[:SEQUENCE_LENGTH], axis=0)
                gesture_features = gesture_features[SEQUENCE_LENGTH:]

                if sequence.shape == (SEQUENCE_LENGTH, FEATURE_DIM):
                    sequence_tensor = torch.from_numpy(sequence).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        probabilities = torch.softmax(
                            bilstm(sequence_tensor), dim=1
                        ).squeeze(0).cpu().numpy()

                    index = int(np.argmax(probabilities))
                    predicted_gesture = GESTURES[index]
                    gesture_confidence = float(probabilities[index])
                    required = IDENTITY_GESTURES[identity]
                    gesture_passed = (
                        predicted_gesture == required
                        and gesture_confidence >= GESTURE_MIN_CONFIDENCE
                    )

                    if liveness_passed and face_status == "MATCH" and gesture_passed:
                        access_status, access_color = "ACCESS GRANTED", GREEN
                    else:
                        access_status, access_color = "ACCESS DENIED", RED

                    report_rows.append({
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "identity": identity,
                        "face_status": face_status,
                        "face_distance": "" if face_distance is None else f"{float(face_distance):.6f}",
                        "liveness_passed": bool(liveness_passed),
                        "liveness_method": "passive_blink_or_head_motion_heuristic",
                        "predicted_gesture": predicted_gesture,
                        "gesture_confidence": f"{gesture_confidence:.6f}",
                        "required_gesture": required,
                        "gesture_passed": bool(gesture_passed),
                        "access": "GRANTED" if access_status == "ACCESS GRANTED" else "DENIED",
                        "reason": "all_checks_passed" if access_status == "ACCESS GRANTED" else "gesture_mismatch_or_check_failed",
                    })

            # 1) Blue face box with only the recognized username.
            if face_box is not None:
                x1, y1, x2, y2 = face_box
                cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
                username = identity if identity != "Unknown" else "Recognizing..."
                draw_label(frame, username, x1, max(24, y1), BLUE)

            # 2) Yellow hand box with only the predicted gesture.
            for box in hand_boxes:
                hx1, hy1, hx2, hy2 = box
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), YELLOW, 2)
                gesture_label = (
                    predicted_gesture if predicted_gesture != "--" else "Detecting gesture..."
                )
                draw_label(
                    frame, gesture_label, hx1, max(24, hy1), YELLOW,
                    scale=0.55, thickness=2
                )

            # 3) Keep the passive liveness indicator.
            live_color = GREEN if liveness_passed else AMBER
            draw_label(frame, liveness_label, 12, 32, live_color, scale=0.55)

            # 4) Keep only the final access decision as the remaining overlay.
            draw_label(
                frame, access_status, 12, 75, access_color,
                scale=0.78, thickness=2
            )

            # No metrics, confidence panel, required-gesture text, or extra instructions.
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

        return 0

    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if face_landmarker is not None:
            face_landmarker.close()
        if hand_landmarker is not None:
            hand_landmarker.close()
        close_worker(worker)

        if report_rows:
            fields = [
                "timestamp", "identity", "face_status", "face_distance",
                "liveness_passed", "liveness_method", "predicted_gesture",
                "gesture_confidence", "required_gesture", "gesture_passed",
                "access", "reason",
            ]
            try:
                with report_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(report_rows)
                print("Dashboard report saved to:", report_path)
            except OSError as exc:
                print("WARNING: Could not save dashboard report:", exc)
        else:
            print("No completed gesture windows were recorded; no dashboard CSV was written.")


if __name__ == "__main__":
    raise SystemExit(main())
