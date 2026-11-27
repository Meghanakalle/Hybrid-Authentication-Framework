import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# ============================================================
# PHASE 5Q.7
# CORRECTED REAL-TIME BiLSTM TEMPORAL GESTURE INFERENCE
#
# IMPORTANT TESTING DESIGN
#
# 1. Camera opens in READY mode.
# 2. No feature extraction occurs automatically.
# 3. SPACE starts ONE fresh 30-frame sequence.
# 4. Exactly 30 new features are collected.
# 5. Exactly ONE BiLSTM prediction is produced.
# 6. Collection stops automatically.
# 7. SPACE starts the next fresh sequence.
# 8. R clears the current sequence and returns to READY.
# 9. Q quits.
#
# This version is intended to fix the previous
# repeated-prediction / pre-test contamination problem.
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CNN_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "efficientnet_b0_webcam_gesture_best.pth"
)

BILSTM_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "bilstm_temporal_gesture_best.pth"
)


# ============================================================
# CONFIGURATION
# ============================================================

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

# Same central ROI used during Phase 5Q.3
# temporal webcam sequence collection.

ROI_X1 = 0.15
ROI_X2 = 0.85

ROI_Y1 = 0.10
ROI_Y2 = 0.90

# Target feature extraction interval.
# Approximately 10 features/second.

FRAME_INTERVAL = 0.10

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# BiLSTM MODEL
# ============================================================

class BiLSTMGestureClassifier(nn.Module):

    def __init__(
        self,
        input_size=FEATURE_DIM,
        hidden_size=128,
        num_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.30
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(
            x
        )

        forward_last = hidden[-2]

        backward_last = hidden[-1]

        temporal_representation = torch.cat(
            [
                forward_last,
                backward_last
            ],
            dim=1
        )

        temporal_representation = self.dropout(
            temporal_representation
        )

        logits = self.classifier(
            temporal_representation
        )

        return logits


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose(
    [
        transforms.Resize(
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406
            ],

            std=[
                0.229,
                0.224,
                0.225
            ]
        )
    ]
)


# ============================================================
# BUILD EFFICIENTNET-B0 FEATURE EXTRACTOR
# ============================================================

def build_efficientnet():

    print(
        "Loading EfficientNet-B0..."
    )

    model = models.efficientnet_b0(
        weights=None
    )

    # The Phase 5M model was trained for
    # 9 gesture classes.

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )

    checkpoint = torch.load(
        CNN_MODEL_PATH,
        map_location=DEVICE
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict"
        in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif (
        isinstance(checkpoint, dict)
        and "state_dict"
        in checkpoint
    ):

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        state_dict = checkpoint

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):

            key = key[
                len("module.") :
            ]

        cleaned_state_dict[
            key
        ] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.to(
        DEVICE
    )

    model.eval()

    # Remove the final classifier.
    # Output = 1280-D EfficientNet-B0 feature.

    feature_extractor = nn.Sequential(
        model.features,
        model.avgpool,
        nn.Flatten()
    )

    feature_extractor.to(
        DEVICE
    )

    feature_extractor.eval()

    return feature_extractor


# ============================================================
# BUILD BiLSTM
# ============================================================

def build_bilstm():

    print(
        "Loading BiLSTM temporal classifier..."
    )

    model = BiLSTMGestureClassifier()

    checkpoint = torch.load(
        BILSTM_MODEL_PATH,
        map_location=DEVICE
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict"
        in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(
        DEVICE
    )

    model.eval()

    return model


# ============================================================
# EXTRACT CENTRAL ROI
# ============================================================

def extract_roi(frame):

    height, width = frame.shape[:2]

    x1 = int(
        width * ROI_X1
    )

    x2 = int(
        width * ROI_X2
    )

    y1 = int(
        height * ROI_Y1
    )

    y2 = int(
        height * ROI_Y2
    )

    roi = frame[
        y1:y2,
        x1:x2
    ]

    return roi, (
        x1,
        y1,
        x2,
        y2
    )


# ============================================================
# EXTRACT 1280-D FEATURE FROM ONE FRAME
# ============================================================

@torch.no_grad()
def extract_feature(
    frame,
    feature_extractor
):

    roi, _ = extract_roi(
        frame
    )

    if roi.size == 0:

        raise RuntimeError(
            "ROI is empty."
        )

    # OpenCV BGR -> RGB

    rgb = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(
        rgb
    )

    tensor = transform(
        pil_image
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.to(
        DEVICE
    )

    feature = feature_extractor(
        tensor
    )

    feature = feature.squeeze(
        0
    )

    if feature.shape[0] != FEATURE_DIM:

        raise RuntimeError(
            "Unexpected feature dimension: "
            f"{feature.shape[0]}"
        )

    feature = (
        feature
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    return feature


# ============================================================
# PREDICT ONE COMPLETE SEQUENCE
# ============================================================

@torch.no_grad()
def predict_sequence(
    feature_buffer,
    bilstm
):

    sequence_array = np.stack(
        list(feature_buffer),
        axis=0
    )

    if sequence_array.shape != (
        SEQUENCE_LENGTH,
        FEATURE_DIM
    ):

        raise RuntimeError(
            "Invalid temporal sequence shape: "
            f"{sequence_array.shape}"
        )

    sequence_tensor = torch.from_numpy(
        sequence_array
    )

    sequence_tensor = sequence_tensor.unsqueeze(
        0
    )

    sequence_tensor = sequence_tensor.to(
        DEVICE
    )

    logits = bilstm(
        sequence_tensor
    )

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    confidence, predicted_index = torch.max(
        probabilities,
        dim=1
    )

    predicted_index = (
        predicted_index
        .item()
    )

    confidence = (
        confidence
        .item()
    )

    probabilities = (
        probabilities
        .squeeze(0)
        .cpu()
        .numpy()
    )

    return (
        predicted_index,
        confidence,
        probabilities
    )


# ============================================================
# DRAW TEXT
# ============================================================

def draw_text(
    frame,
    text,
    position,
    scale=0.7
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "PHASE 5Q.7 - "
        "CORRECTED REAL-TIME BiLSTM GESTURE TEST"
    )
    print("=" * 70)

    print()

    print(
        f"Device       : {DEVICE}"
    )

    print(
        f"Sequence     : "
        f"{SEQUENCE_LENGTH} frames"
    )

    print(
        f"Feature size : "
        f"{FEATURE_DIM}"
    )

    print(
        "ROI          : "
        "15%-85% width, "
        "10%-90% height"
    )

    print()

    # --------------------------------------------------------
    # Verify model files
    # --------------------------------------------------------

    if not CNN_MODEL_PATH.exists():

        raise FileNotFoundError(
            "EfficientNet model not found:\n"
            f"{CNN_MODEL_PATH}"
        )

    if not BILSTM_MODEL_PATH.exists():

        raise FileNotFoundError(
            "BiLSTM model not found:\n"
            f"{BILSTM_MODEL_PATH}"
        )

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    feature_extractor = (
        build_efficientnet()
    )

    print(
        "EfficientNet feature extractor: PASS"
    )

    bilstm = build_bilstm()

    print(
        "BiLSTM model: PASS"
    )

    # --------------------------------------------------------
    # Open webcam
    # --------------------------------------------------------

    print()
    print(
        "Opening webcam..."
    )

    camera = cv2.VideoCapture(
        0
    )

    if not camera.isOpened():

        raise RuntimeError(
            "Could not open webcam."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )

    actual_width = int(
        camera.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    actual_height = int(
        camera.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    print(
        f"Camera resolution: "
        f"{actual_width}x{actual_height}"
    )

    # --------------------------------------------------------
    # Controls
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CONTROLS")
    print("=" * 70)

    print(
        "SPACE = start ONE new 30-frame test"
    )

    print(
        "R     = reset current test"
    )

    print(
        "Q     = quit"
    )

    print("=" * 70)

    print()
    print(
        "Camera is READY."
    )

    print(
        "No frames will be collected yet."
    )

    print(
        "Position your hand, then press SPACE."
    )

    # --------------------------------------------------------
    # Test state
    # --------------------------------------------------------

    STATE_READY = "READY"
    STATE_COLLECTING = "COLLECTING"
    STATE_RESULT = "RESULT"

    state = STATE_READY

    feature_buffer = deque(
        maxlen=SEQUENCE_LENGTH
    )

    current_prediction = None

    current_confidence = 0.0

    current_probabilities = None

    sequence_number = 0

    completed_sequences = 0

    total_features_collected = 0

    last_feature_time = time.time()

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    display_fps = 0.0

    fps_counter = 0

    fps_start = time.time()

    # --------------------------------------------------------
    # Main camera loop
    # --------------------------------------------------------

    running = True

    try:

        while running:

            ret, frame = camera.read()

            if not ret:

                print(
                    "Failed to read webcam frame."
                )

                break

            current_time = time.time()

            # ------------------------------------------------
            # FPS
            # ------------------------------------------------

            fps_counter += 1

            fps_elapsed = (
                current_time
                - fps_start
            )

            if fps_elapsed >= 1.0:

                display_fps = (
                    fps_counter
                    / fps_elapsed
                )

                fps_counter = 0

                fps_start = current_time

            # ------------------------------------------------
            # ROI
            # ------------------------------------------------

            roi, (
                x1,
                y1,
                x2,
                y2
            ) = extract_roi(
                frame
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                2
            )

            # ------------------------------------------------
            # ONLY COLLECT FEATURES WHEN
            # STATE == COLLECTING
            # ------------------------------------------------

            if state == STATE_COLLECTING:

                if (
                    current_time
                    - last_feature_time
                    >= FRAME_INTERVAL
                ):

                    last_feature_time = (
                        current_time
                    )

                    try:

                        feature = extract_feature(
                            frame,
                            feature_extractor
                        )

                        feature_buffer.append(
                            feature
                        )

                        total_features_collected += 1

                        current_count = len(
                            feature_buffer
                        )

                        # ------------------------------------
                        # EXACTLY 30 FEATURES
                        # ------------------------------------

                        if (
                            current_count
                            == SEQUENCE_LENGTH
                        ):

                            print()
                            print(
                                f"Sequence "
                                f"{sequence_number} "
                                "completed."
                            )

                            print(
                                "Running ONE BiLSTM "
                                "prediction..."
                            )

                            (
                                predicted_index,
                                confidence,
                                probabilities
                            ) = predict_sequence(
                                feature_buffer,
                                bilstm
                            )

                            current_prediction = (
                                GESTURES[
                                    predicted_index
                                ]
                            )

                            current_confidence = (
                                confidence
                            )

                            current_probabilities = (
                                probabilities
                            )

                            completed_sequences += 1

                            # --------------------------------
                            # IMPORTANT:
                            # STOP COLLECTION HERE.
                            #
                            # This prevents repeated
                            # predictions on the same
                            # 30-frame sequence.
                            # --------------------------------

                            state = STATE_RESULT

                            print(
                                f"Prediction: "
                                f"{current_prediction}"
                            )

                            print(
                                f"Confidence: "
                                f"{current_confidence * 100:.2f}%"
                            )

                            print(
                                "Press SPACE for "
                                "a new test."
                            )

                    except Exception as error:

                        print()
                        print(
                            "Feature extraction error:"
                        )

                        print(
                            error
                        )

                        # Safely reset.
                        feature_buffer.clear()

                        current_prediction = None

                        current_confidence = 0.0

                        current_probabilities = None

                        state = STATE_READY

            # ------------------------------------------------
            # DISPLAY STATE
            # ------------------------------------------------

            draw_text(
                frame,
                f"State: {state}",
                (20, 30),
                0.75
            )

            draw_text(
                frame,
                f"FPS: {display_fps:.1f}",
                (20, 60),
                0.65
            )

            # ------------------------------------------------
            # READY
            # ------------------------------------------------

            if state == STATE_READY:

                draw_text(
                    frame,
                    "Press SPACE to start test",
                    (20, 100),
                    0.70
                )

                draw_text(
                    frame,
                    "No frames collected",
                    (20, 135),
                    0.65
                )

            # ------------------------------------------------
            # COLLECTING
            # ------------------------------------------------

            elif state == STATE_COLLECTING:

                draw_text(
                    frame,
                    f"Collecting: "
                    f"{len(feature_buffer)}/"
                    f"{SEQUENCE_LENGTH}",
                    (20, 100),
                    0.70
                )

                draw_text(
                    frame,
                    "Perform ONE gesture",
                    (20, 135),
                    0.65
                )

            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            elif state == STATE_RESULT:

                draw_text(
                    frame,
                    f"Gesture: "
                    f"{current_prediction}",
                    (20, 100),
                    0.75
                )

                draw_text(
                    frame,
                    f"Confidence: "
                    f"{current_confidence * 100:.2f}%",
                    (20, 135),
                    0.70
                )

                draw_text(
                    frame,
                    "SPACE = new test",
                    (20, 170),
                    0.65
                )

                draw_text(
                    frame,
                    "R = reset",
                    (20, 205),
                    0.65
                )

            # ------------------------------------------------
            # Sequence counter
            # ------------------------------------------------

            draw_text(
                frame,
                f"Completed tests: "
                f"{completed_sequences}",
                (20, 245),
                0.60
            )

            # ------------------------------------------------
            # Display webcam
            # ------------------------------------------------

            cv2.imshow(
                "Phase 5Q.7 - "
                "Corrected BiLSTM Gesture Test",
                frame
            )

            # ------------------------------------------------
            # Keyboard
            # ------------------------------------------------

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            # ------------------------------------------------
            # Q = QUIT
            # ------------------------------------------------

            if key == ord("q"):

                running = False

            # ------------------------------------------------
            # SPACE = START NEW TEST
            # ------------------------------------------------

            elif key == 32:

                # Completely clear previous data.

                feature_buffer.clear()

                current_prediction = None

                current_confidence = 0.0

                current_probabilities = None

                sequence_number += 1

                # IMPORTANT:
                # Start the 30-frame timer NOW,
                # not when the camera opened.

                last_feature_time = (
                    time.time()
                )

                state = STATE_COLLECTING

                print()
                print("=" * 60)
                print(
                    f"STARTING TEST "
                    f"SEQUENCE #{sequence_number}"
                )
                print("=" * 60)

                print(
                    "Buffer cleared."
                )

                print(
                    "Collecting exactly "
                    f"{SEQUENCE_LENGTH} new frames."
                )

                print(
                    "Perform the gesture now."
                )

            # ------------------------------------------------
            # R = RESET
            # ------------------------------------------------

            elif key == ord("r"):

                # Completely discard current
                # sequence and prediction.

                feature_buffer.clear()

                current_prediction = None

                current_confidence = 0.0

                current_probabilities = None

                # Return to READY.
                # No automatic collection.

                state = STATE_READY

                last_feature_time = (
                    time.time()
                )

                print()
                print(
                    "RESET"
                )

                print(
                    "Current sequence cleared."
                )

                print(
                    "Current prediction cleared."
                )

                print(
                    "Returned to READY state."
                )

                print(
                    "Press SPACE to begin "
                    "a new test."
                )

    finally:

        camera.release()

        cv2.destroyAllWindows()

    # --------------------------------------------------------
    # SESSION SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHASE 5Q.7 SESSION SUMMARY")
    print("=" * 70)

    print(
        f"Completed test sequences : "
        f"{completed_sequences}"
    )

    print(
        f"Total features collected: "
        f"{total_features_collected}"
    )

    print(
        "Expected features per "
        "completed sequence: "
        f"{SEQUENCE_LENGTH}"
    )

    if completed_sequences > 0:

        expected_features = (
            completed_sequences
            * SEQUENCE_LENGTH
        )

        print(
            f"Expected total features : "
            f"{expected_features}"
        )

        if (
            total_features_collected
            == expected_features
        ):

            print(
                "Feature count check     : PASS"
            )

        else:

            print(
                "Feature count check     : REVIEW"
            )

    else:

        print(
            "No completed test sequences."
        )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "This phase currently records "
        "predictions and confidence."
    )

    print(
        "It does NOT claim live accuracy "
        "until each test is assigned a "
        "known ground-truth gesture."
    )

    print()

    print(
        "OVERALL RESULT: LIVE TEST COMPLETED"
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()