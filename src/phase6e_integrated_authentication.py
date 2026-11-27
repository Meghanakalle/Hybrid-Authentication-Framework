
#!/usr/bin/env python
"""
Phase 6E: Integrated face + active liveness + temporal gesture authentication.

Run from the project root using the GUI-enabled .venv:

    python src\phase6e_integrated_authentication.py

Prototype only. This is not a security-grade anti-spoof system.
Existing gallery files, datasets, and checkpoints are read-only.
"""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FACE_WORKER_SCRIPT = ROOT / "src" / "phase6c_live_face_recognition.py"
FACENET_PYTHON = ROOT / ".facenet_venv" / "Scripts" / "python.exe"

GALLERY_PATH = (
    ROOT / "results" / "face" / "phase6_face_gallery_embeddings.npy"
)
METADATA_PATH = (
    ROOT / "results" / "face" / "phase6_face_gallery_metadata.csv"
)

LANDMARKER_PATH = ROOT / "models" / "liveness" / "face_landmarker.task"
CNN_MODEL_PATH = (
    ROOT / "models" / "gesture" / "efficientnet_b0_webcam_gesture_best.pth"
)
BILSTM_MODEL_PATH = (
    ROOT / "models" / "gesture" / "bilstm_temporal_gesture_best.pth"
)

REPORT_DIR = ROOT / "reports" / "phase6"


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

CAMERA_INDEX = 0

# This threshold is now explicitly passed to the FaceNet worker.
FACE_DISTANCE_THRESHOLD = 0.365

GESTURE_MIN_CONFIDENCE = 0.60

IDENTITY_GESTURES = {
    "Dakshu": "forward",
    "Hasini": "wave",
    "Meghana": "backward",
    "Raziya": "anticlockwise",
}

GESTURES = [
    "anticlockwise",
    "backward",
    "clockwise",
    "down",
    "forward",
    "left",
    "right",
    "up",
    "wave",
]

NUM_CLASSES = len(GESTURES)
SEQUENCE_LENGTH = 30
FEATURE_DIM = 1280
IMAGE_SIZE = 224

ROI_X1, ROI_X2 = 0.15, 0.85
ROI_Y1, ROI_Y2 = 0.10, 0.90

FRAME_INTERVAL = 0.10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Phase 6D V3 liveness settings
BASELINE_SECONDS = 1.8
CALIBRATION_TURN_SECONDS = 2.0
CHALLENGE_TURN_SECONDS = 2.5
RETURN_TIMEOUT_SECONDS = 5.0

MIN_DELTA = 0.10
RETURN_TOLERANCE = 0.13
WINDOW_SIZE = 5
MIN_SAMPLES = 8

WINDOW_NAME = "Phase 6E - Integrated Authentication"


# ---------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------

transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ---------------------------------------------------------------------
# Temporal gesture model
# ---------------------------------------------------------------------

class BiLSTMGestureClassifier(nn.Module):
    def __init__(
        self,
        input_size=FEATURE_DIM,
        hidden_size=128,
        num_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.30,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)

        forward_last = hidden[-2]
        backward_last = hidden[-1]

        temporal_representation = torch.cat(
            [forward_last, backward_last],
            dim=1,
        )

        return self.classifier(self.dropout(temporal_representation))


def get_state_dict(checkpoint, allow_state_dict=True):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif (
        allow_state_dict
        and isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    cleaned = {}

    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    return cleaned


def load_gesture_models():
    for path in (CNN_MODEL_PATH, BILSTM_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Gesture checkpoint not found: {path}"
            )

    print(f"Loading gesture models on {DEVICE}...")

    cnn = models.efficientnet_b0(weights=None)
    cnn.classifier[1] = nn.Linear(
        cnn.classifier[1].in_features,
        NUM_CLASSES,
    )

    cnn_checkpoint = torch.load(
        CNN_MODEL_PATH,
        map_location=DEVICE,
    )
    cnn.load_state_dict(
        get_state_dict(cnn_checkpoint),
        strict=True,
    )
    cnn.to(DEVICE).eval()

    bilstm = BiLSTMGestureClassifier()

    bilstm_checkpoint = torch.load(
        BILSTM_MODEL_PATH,
        map_location=DEVICE,
    )
    bilstm.load_state_dict(
        get_state_dict(
            bilstm_checkpoint,
            allow_state_dict=False,
        ),
        strict=True,
    )
    bilstm.to(DEVICE).eval()

    feature_extractor = nn.Sequential(
        cnn.features,
        cnn.avgpool,
        nn.Flatten(),
    ).to(DEVICE).eval()

    return feature_extractor, bilstm


# ---------------------------------------------------------------------
# Face landmark and liveness helpers
# ---------------------------------------------------------------------

def make_landmarker():
    if not LANDMARKER_PATH.is_file():
        raise FileNotFoundError(
            f"MediaPipe face landmarker model not found: {LANDMARKER_PATH}"
        )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARKER_PATH.resolve())
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def nose_offset(landmarks):
    try:
        nose = float(landmarks[1].x)
        a = float(landmarks[33].x)
        b = float(landmarks[263].x)

        width = abs(b - a)

        if width < 1e-4:
            return None

        return (nose - (a + b) / 2) / width

    except (IndexError, AttributeError, TypeError, ValueError):
        return None


def read_liveness_value(landmarker, frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = landmarker.detect_for_video(
        mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        ),
        timestamp_ms,
    )

    if not result.face_landmarks:
        return None

    value = nose_offset(result.face_landmarks[0])

    if value is not None and np.isfinite(value):
        return value

    return None


# ---------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------

def draw(
    frame,
    message,
    color=(0, 255, 255),
    second_line="Q/ESC: quit",
):
    cv2.putText(
        frame,
        message,
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        second_line,
        (12, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    cv2.imshow(WINDOW_NAME, frame)


def read_frame(cap):
    ok, frame = cap.read()

    if not ok:
        raise RuntimeError("Could not read a webcam frame.")

    return frame


def wait_for_space(cap, message):
    while True:
        frame = read_frame(cap)
        draw(frame, message, (255, 255, 255))

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            return False

        if key == 32:
            return True


def capture_window(
    cap,
    landmarker,
    timestamp_ms,
    seconds,
    label,
):
    values = []
    end = time.monotonic() + seconds

    while time.monotonic() < end:
        ok, frame = cap.read()

        if not ok:
            continue

        timestamp_ms += 33

        value = read_liveness_value(
            landmarker,
            frame,
            timestamp_ms,
        )

        if value is not None:
            values.append(value)

        draw(frame, label)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            return values, timestamp_ms, True

    return values, timestamp_ms, False


# ---------------------------------------------------------------------
# Active liveness challenge
# ---------------------------------------------------------------------

def center_baseline(cap, landmarker, timestamp_ms):
    values, timestamp_ms, quit_requested = capture_window(
        cap,
        landmarker,
        timestamp_ms,
        BASELINE_SECONDS,
        "Look straight at the camera",
    )

    if quit_requested:
        return None, timestamp_ms, True

    if len(values) < MIN_SAMPLES:
        return None, timestamp_ms, False

    return float(np.median(values)), timestamp_ms, False


def peak_delta(values, baseline):
    if not values:
        return 0.0

    smoothed = []

    for i in range(len(values)):
        chunk = values[max(0, i - WINDOW_SIZE + 1):i + 1]
        smoothed.append(float(np.median(chunk)) - baseline)

    return max(smoothed, key=lambda value: abs(value))


def calibrate_direction(
    cap,
    landmarker,
    timestamp_ms,
    direction,
):
    print(
        f"Calibration: turn toward SCREEN {direction}, "
        "hold, then return to center."
    )

    baseline, timestamp_ms, quit_requested = center_baseline(
        cap,
        landmarker,
        timestamp_ms,
    )

    if quit_requested:
        return None, timestamp_ms, True

    if baseline is None:
        print("Calibration failed: face was not detected steadily.")
        return None, timestamp_ms, False

    values, timestamp_ms, quit_requested = capture_window(
        cap,
        landmarker,
        timestamp_ms,
        CALIBRATION_TURN_SECONDS,
        f"CALIBRATION: turn toward SCREEN {direction}",
    )

    if quit_requested:
        return None, timestamp_ms, True

    delta = peak_delta(values, baseline)
    print(f"Calibration {direction}: measured delta {delta:+.3f}")

    _, timestamp_ms, quit_requested = capture_window(
        cap,
        landmarker,
        timestamp_ms,
        1.3,
        "Return to center",
    )

    return delta, timestamp_ms, quit_requested


def run_liveness_challenge(cap, landmarker, timestamp_ms):
    print(
        "\nLIVENESS: calibrate your screen-left and screen-right head turns."
    )
    print(
        "Keep your full face visible, follow each instruction, "
        "and return to center."
    )

    if not wait_for_space(cap, "SPACE: begin liveness calibration"):
        return False, timestamp_ms, "user_quit"

    left_delta, timestamp_ms, quit_requested = calibrate_direction(
        cap,
        landmarker,
        timestamp_ms,
        "LEFT",
    )

    if quit_requested:
        return False, timestamp_ms, "user_quit"

    right_delta, timestamp_ms, quit_requested = calibrate_direction(
        cap,
        landmarker,
        timestamp_ms,
        "RIGHT",
    )

    if quit_requested:
        return False, timestamp_ms, "user_quit"

    if (
        left_delta is None
        or right_delta is None
        or abs(left_delta) < MIN_DELTA
        or abs(right_delta) < MIN_DELTA
        or left_delta * right_delta >= 0
    ):
        print(
            "LIVENESS FAILED: calibration did not detect "
            "opposite LEFT/RIGHT movements."
        )
        return False, timestamp_ms, "calibration_failed"

    direction_sign = {
        "LEFT": 1 if left_delta > 0 else -1,
        "RIGHT": 1 if right_delta > 0 else -1,
    }

    direction = random.choice(["LEFT", "RIGHT"])

    print(
        f"Randomized challenge: turn toward SCREEN {direction}, "
        "hold, then return to center."
    )

    baseline, timestamp_ms, quit_requested = center_baseline(
        cap,
        landmarker,
        timestamp_ms,
    )

    if quit_requested:
        return False, timestamp_ms, "user_quit"

    if baseline is None:
        return False, timestamp_ms, "unstable_baseline"

    values, timestamp_ms, quit_requested = capture_window(
        cap,
        landmarker,
        timestamp_ms,
        CHALLENGE_TURN_SECONDS,
        f"TURN TOWARD SCREEN {direction}",
    )

    if quit_requested:
        return False, timestamp_ms, "user_quit"

    delta = peak_delta(values, baseline)

    turn_detected = abs(delta) >= MIN_DELTA

    direction_correct = bool(
        turn_detected
        and np.sign(delta) == direction_sign[direction]
    )

    returned = False

    if direction_correct:
        print("Correct direction detected. Return to center.")

        deadline = time.monotonic() + RETURN_TIMEOUT_SECONDS
        center_values = []

        while time.monotonic() < deadline:
            ok, frame = cap.read()

            if not ok:
                continue

            timestamp_ms += 33

            value = read_liveness_value(
                landmarker,
                frame,
                timestamp_ms,
            )

            if value is not None:
                center_values.append(value)

                if len(center_values) > WINDOW_SIZE:
                    center_values.pop(0)

                if (
                    len(center_values) >= WINDOW_SIZE
                    and abs(
                        float(np.median(center_values)) - baseline
                    ) <= RETURN_TOLERANCE
                ):
                    returned = True
                    break

            draw(frame, "Return face to center")

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                return False, timestamp_ms, "user_quit"

    passed = bool(
        turn_detected
        and direction_correct
        and returned
    )

    print(
        f"LIVENESS {'PASSED' if passed else 'FAILED'} "
        f"| requested={direction} "
        f"| delta={delta:+.3f} "
        f"| direction_correct={direction_correct} "
        f"| returned={returned}"
    )

    if passed:
        reason = "correct_direction_and_return"
    elif turn_detected and not direction_correct:
        reason = "wrong_direction"
    elif direction_correct:
        reason = "return_not_detected"
    else:
        reason = "turn_not_detected"

    return passed, timestamp_ms, reason


# ---------------------------------------------------------------------
# FaceNet worker
# ---------------------------------------------------------------------

def start_face_worker():
    required = [
        FACE_WORKER_SCRIPT,
        FACENET_PYTHON,
        GALLERY_PATH,
        METADATA_PATH,
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required FaceNet/gallery file(s) missing:\n  "
            + "\n  ".join(missing)
        )

    # IMPORTANT FIX:
    # Pass the integrated threshold to the separate FaceNet worker.
    worker_env = os.environ.copy()
    worker_env["FACE_DISTANCE_THRESHOLD"] = str(
        FACE_DISTANCE_THRESHOLD
    )

    print(
        "Starting FaceNet worker with cosine-distance threshold "
        f"{FACE_DISTANCE_THRESHOLD:.3f}"
    )

    worker = subprocess.Popen(
        [
            str(FACENET_PYTHON),
            str(FACE_WORKER_SCRIPT),
            "--worker",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        encoding="utf-8",
        bufsize=1,
        cwd=str(ROOT),
        env=worker_env,
    )

    time.sleep(2.0)

    if worker.poll() is not None:
        raise RuntimeError(
            "FaceNet worker exited during startup; "
            "check its error output."
        )

    return worker


def recognize_face(worker, frame, temp_dir):
    image_path = Path(temp_dir) / "phase6e_face_capture.jpg"

    if not cv2.imwrite(str(image_path), frame):
        raise RuntimeError("Could not write temporary face frame.")

    worker.stdin.write(
        json.dumps({"image_path": str(image_path)}) + "\n"
    )
    worker.stdin.flush()

    response_line = worker.stdout.readline()

    if not response_line:
        raise RuntimeError("FaceNet worker returned no response.")

    result = json.loads(response_line)

    try:
        image_path.unlink(missing_ok=True)
    except OSError:
        pass

    if not result.get("ok"):
        raise RuntimeError(
            result.get("error", "Unknown FaceNet worker error")
        )

    return result


# ---------------------------------------------------------------------
# Gesture feature extraction and prediction
# ---------------------------------------------------------------------

def extract_feature(frame, feature_extractor):
    height, width = frame.shape[:2]

    x1 = int(width * ROI_X1)
    x2 = int(width * ROI_X2)
    y1 = int(height * ROI_Y1)
    y2 = int(height * ROI_Y2)

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        raise RuntimeError("Gesture ROI is empty.")

    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

    tensor = transform(
        Image.fromarray(rgb)
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        feature = feature_extractor(tensor).squeeze(0)

    if feature.shape[0] != FEATURE_DIM:
        raise RuntimeError(
            f"Unexpected feature dimension: {feature.shape[0]}"
        )

    return feature.cpu().numpy().astype(np.float32)


def predict_gesture(cap, feature_extractor, bilstm):
    print(
        "\nGesture check: show the required hand gesture clearly "
        "in the central camera area."
    )
    print(
        "The system will collect exactly 30 fresh features, "
        "then make one prediction."
    )

    if not wait_for_space(cap, "SPACE: collect 30 gesture frames"):
        return None, None, "user_quit"

    features = []
    next_capture = time.monotonic()

    while len(features) < SEQUENCE_LENGTH:
        frame = read_frame(cap)
        now = time.monotonic()

        if now >= next_capture:
            features.append(
                extract_feature(frame, feature_extractor)
            )
            next_capture = now + FRAME_INTERVAL

        draw(
            frame,
            f"Collecting gesture sequence: "
            f"{len(features)}/{SEQUENCE_LENGTH}",
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            return None, None, "user_quit"

    sequence = np.stack(features, axis=0)

    if sequence.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
        raise RuntimeError(
            f"Invalid gesture sequence shape: {sequence.shape}"
        )

    sequence_tensor = (
        torch.from_numpy(sequence)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():
        probabilities = (
            torch.softmax(bilstm(sequence_tensor), dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

    predicted_index = int(np.argmax(probabilities))

    return (
        GESTURES[predicted_index],
        float(probabilities[predicted_index]),
        "ok",
    )


# ---------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------

def close_worker(worker):
    if worker is None:
        return

    try:
        if worker.stdin:
            worker.stdin.close()

        worker.terminate()
        worker.wait(timeout=5)

    except Exception:
        try:
            worker.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------
# Main authentication flow
# ---------------------------------------------------------------------

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = (
        REPORT_DIR / f"phase6e_integrated_auth_{stamp}.csv"
    )

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "identity": "",
        "face_status": "",
        "face_distance": "",
        "liveness_passed": False,
        "liveness_reason": "",
        "predicted_gesture": "",
        "gesture_confidence": "",
        "required_gesture": "",
        "gesture_passed": False,
        "access": "DENIED",
        "reason": "",
    }

    cap = None
    landmarker = None
    worker = None

    try:
        print("=" * 70)
        print(
            "PHASE 6E - INTEGRATED FACE + LIVENESS + "
            "GESTURE AUTHENTICATION"
        )
        print("=" * 70)

        print(
            "Access is granted only if face, liveness, "
            "and assigned gesture all pass."
        )
        print(
            "Prototype only; not a security-grade anti-spoof system."
        )
        print(
            f"Configured face-distance threshold: "
            f"{FACE_DISTANCE_THRESHOLD:.3f}"
        )

        feature_extractor, bilstm = load_gesture_models()
        landmarker = make_landmarker()
        worker = start_face_worker()

        cap = cv2.VideoCapture(CAMERA_INDEX)

        if not cap.isOpened():
            raise RuntimeError(
                "Could not open webcam. Check camera permissions/index."
            )

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        timestamp_ms = int(time.monotonic() * 1000)

        if not wait_for_space(
            cap,
            "SPACE: start one authentication attempt",
        ):
            row["reason"] = "user_quit"
            return 0

        # 1. Active liveness check.
        liveness_passed, timestamp_ms, liveness_reason = (
            run_liveness_challenge(
                cap,
                landmarker,
                timestamp_ms,
            )
        )

        row["liveness_passed"] = liveness_passed
        row["liveness_reason"] = liveness_reason

        if not liveness_passed:
            row["reason"] = "liveness_" + liveness_reason

            print(
                "\nACCESS DENIED: liveness check did not pass."
            )

            return 0 if liveness_reason == "user_quit" else 1

        # 2. Face identity verification.
        if not wait_for_space(
            cap,
            "Liveness passed. SPACE: verify registered face",
        ):
            row["reason"] = "user_quit"
            return 0

        face_frame = read_frame(cap)

        face_result = recognize_face(
            worker,
            face_frame,
            tempfile.gettempdir(),
        )

        row["face_status"] = face_result.get("status", "")
        row["identity"] = face_result.get("identity", "Unknown")

        distance = face_result.get("distance")

        row["face_distance"] = (
            ""
            if distance is None
            else f"{float(distance):.6f}"
        )

        print(
            f"Face result: {row['face_status']} "
            f"| identity={row['identity']} "
            f"| distance={distance if distance is not None else 'N/A'}"
        )

        if (
            row["face_status"] != "MATCH"
            or row["identity"] not in IDENTITY_GESTURES
        ):
            row["reason"] = "face_not_registered_or_unknown"

            print(
                "\nACCESS DENIED: face was not matched "
                "to a registered identity."
            )

            return 1

        # 3. One fresh 30-frame BiLSTM gesture prediction.
        required_gesture = IDENTITY_GESTURES[row["identity"]]
        row["required_gesture"] = required_gesture

        predicted, confidence, gesture_status = predict_gesture(
            cap,
            feature_extractor,
            bilstm,
        )

        if gesture_status != "ok":
            row["reason"] = gesture_status
            return 0

        row["predicted_gesture"] = predicted
        row["gesture_confidence"] = f"{confidence:.6f}"

        row["gesture_passed"] = bool(
            predicted == required_gesture
            and confidence >= GESTURE_MIN_CONFIDENCE
        )

        print(
            f"Gesture result: {predicted} ({confidence:.1%}); "
            f"required={required_gesture}; "
            f"confidence minimum={GESTURE_MIN_CONFIDENCE:.0%}"
        )

        # 4. Final decision: all checks must pass.
        if (
            liveness_passed
            and row["face_status"] == "MATCH"
            and row["identity"] in IDENTITY_GESTURES
            and row["gesture_passed"]
        ):
            row["access"] = "GRANTED"
            row["reason"] = "all_checks_passed"

            print("\n" + "=" * 70)
            print("ACCESS GRANTED")
            print(f"Authenticated identity: {row['identity']}")
            print("=" * 70)

        else:
            row["access"] = "DENIED"
            row["reason"] = "gesture_mismatch_or_low_confidence"

            print(
                "\nACCESS DENIED: required gesture did not pass."
            )

        return 0

    except Exception as exc:
        row["reason"] = (
            f"error:{type(exc).__name__}:{exc}"
        )

        print(
            f"\nERROR: {type(exc).__name__}: {exc}"
        )

        return 1

    finally:
        if cap is not None:
            cap.release()

        cv2.destroyAllWindows()

        if landmarker is not None:
            landmarker.close()

        close_worker(worker)

        try:
            with report_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(row.keys()),
                )
                writer.writeheader()
                writer.writerow(row)

            print(
                "\nAuthentication report saved to:",
                report_path,
            )
            print(
                "Existing gallery, datasets, and model checkpoints "
                "were not modified."
            )

        except Exception as exc:
            print(
                "WARNING: Could not save authentication report:",
                exc,
            )


if __name__ == "__main__":
    raise SystemExit(main())
