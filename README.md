# Hybrid Authentication Framework Using Face and Hand Gestures

## 1. Project Overview

The **Hybrid Authentication Framework Using Face and Hand Gestures** is a contactless multimodal authentication system. It combines facial identity verification with a user-specific hand gesture and a liveness check. The system grants access only when the required authentication checks succeed.

The project was developed in phases covering dataset inspection and cleaning, gesture-model development, face recognition, live gesture validation, liveness checking, integrated authentication, and Phase 6F evaluation/dashboard reporting.

## 3. Main Objectives

- Identify a registered user through face recognition.
- Detect and classify a hand gesture from camera input.
- Associate a predefined gesture with each registered user.
- Include a liveness check in the authentication flow.
- Combine the checks into one access decision.
- Record results and evaluate the system using accuracy, precision, recall, F1-score, FAR and FRR.

## 3. Project Directory Structure

The following tree reflects the project structure supplied for this README. The phase scripts listed below are located inside `src/`.

```text
Project/
├── .facenet_venv/
├── .venv/
├── datasets/
│   ├── clean/
│   ├── quarantine/
│   └── raw/
├── models/
│   ├── face/
│   ├── gesture/
│   ├── liveness/
│   └── mediapipe/
├── reports/
│   ├── phase1/
│   ├── phase2/
│   ├── phase3/
│   ├── phase4/
│   ├── phase5/
│   └── phase6/
├── results/
│   ├── face/
│   └── gesture/
├── src/
│   ├── __pycache__/
│   ├── hybrid_auth_dashboard.html
│   ├── phase1_dataset_audit.py
│   ├── phase2b_inspect_group84.py
│   ├── phase2c_safe_cleaning.py
│   ├── phase2d_verify_clean_dataset.py
│   ├── phase2_duplicate_analysis.py
│   ├── phase3_preprocessing_audit.py
│   ├── phase3b_verify_clean_handnavigation.py
│   ├── phase3c_mediapipe_hand_audit.py
│   ├── phase3d_prepare_gesture_dataset.py
│   ├── phase3e_train_gesture_classifier.py
│   ├── phase3f_validate_gesture_model.py
│   ├── phase4a_face_dataset_audit.py
│   ├── phase4b_face_preprocessing.py
│   ├── phase4c_generate_face_embeddings.py
│   ├── phase4d_evaluate_face_embeddings.py
│   ├── phase4e_face_threshold_analysis.py
│   ├── phase5a_custom_gesture_audit.py
│   ├── phase5b_custom_gesture_preprocessing.py
│   ├── phase5c_custom_gesture_mediapipe_audit.py
│   ├── phase5d_webcam_test.py
│   ├── phase5e_controlled_realtime_gesture_test.py
│   ├── phase5e_realtime_gesture_test.py
│   ├── phase5f_opencv_hand_region_test.py
│   ├── phase5g_opencv_hand_crop_test.py
│   ├── phase5h_opencv_segmentation_diagnostic.py
│   ├── phase5i_motion_hand_region_test.py
│   ├── phase5j_collect_webcam_gesture_dataset.py
│   ├── phase5k_webcam_gesture_dataset_audit.py
│   ├── phase5l_create_webcam_gesture_split.py
│   ├── phase5m_train_webcam_gesture_classifier.py
│   ├── phase5n_controlled_live_gesture_validation.py
│   ├── phase5o_live_gesture_diagnostic.py
│   ├── phase5p_temporal_gesture_smoothing.py
│   ├── phase5q1_sequence_collection_test.py
│   ├── phase5q2_validate_sequence_test.py
│   ├── phase5q3_collect_temporal_gesture_dataset.py
│   ├── phase5q4_validate_temporal_dataset.py
│   ├── phase5q5_create_temporal_split.py
│   ├── phase5q6a_extract_temporal_features.py
│   ├── phase5q6b_train_bilstm.py
│   ├── phase5q7_realtime_bilstm_gesture.py
│   ├── phase5q8_controlled_live_validation.py
│   ├── phase5q9_targeted_left_up_validation.py
│   ├── phase5q10_full_live_validation.py
│   ├── phase6a_capture_meghana_faces_gui.py
│   ├── phase6b_build_face_gallery.py
│   ├── phase6c_live_face_recognition.py
│   ├── phase6c_live_face_recognition.py.bak
│   ├── phase6d_live_liveness_check.py
│   ├── phase6e_integrated_authentication.py
│   ├── phase6e_integrated_authentication.py.bak
│   ├── phase6f_calculate_metrics.py
│   ├── phase6f_evaluate_system.py
│   └── phase6f_live_dashboard.py
├── README.md
└── requirements.txt
```

 The extracted `reports/` directory is organized by phases 1–6. `results/` contains generated face and gesture results. Model checkpoints are stored under `models/`.

## 4. Technologies and Model Components

The reports and implementation artifacts identify the following technologies and components:

| Component | Technology / model | Role |
|---|---|---|
| Main implementation | Python | Application and experiment scripts |
| Camera and image processing | OpenCV | Webcam frames and image processing |
| Face detection | MTCNN | Locate face regions |
| Face representation | FaceNet InceptionResnetV1 pretrained on VGGFace2 | Generate 512-dimensional face embeddings |
| Hand landmark tracking | MediaPipe Hands / MediaPipe Tasks | Detect hand landmarks |
| Static image gesture model | EfficientNet-B0 | Classify the nine gesture classes |
| Temporal gesture model | EfficientNet-B0 features + BiLSTM | Model gesture sequences over time |
| Deep learning runtime | PyTorch | Model training and inference |
| Dashboard | HTML, CSS and JavaScript | Display evaluation metrics and charts |

The report artifacts show CPU execution for the face embedding and several gesture training/evaluation stages. The project contains two virtual-environment folders: `.venv` and `.facenet_venv`.

## 5. Dataset Preparation and Auditing

### Phase 1 — Dataset audit

The Phase 1 report records:

- 232,606 images discovered.
- 232,606 valid images.
- 0 corrupted images.
- 84 exact-duplicate groups identified.
- Dataset categories included VGGFace2, LFW, HandNavigation, custom faces and custom gestures.
- Four registered identities: Dakshu, Hasini, Meghana and Raziya.

The audit report distinguishes general development/evaluation datasets from the custom registered-user data used by the authentication system.

### Phase 2 — Duplicate and leakage analysis

The HandNavigation dataset contained 21,600 raw images. Four images from a duplicate group that crossed gesture classes and Train/Test were quarantined.

Final verification reported:

- 21,596 clean images.
- 4 quarantined images.
- 0 remaining exact-duplicate groups.
- 0 remaining Train/Test leakage groups.
- Verification passed.

The raw dataset was preserved; quarantined items were separated rather than silently treated as clean training data.

### Phase 3 — Gesture dataset preparation

The clean HandNavigation dataset contained 21,596 images across nine classes:

`anticlockwise`, `backward`, `clockwise`, `down`, `forward`, `left`, `right`, `up`, `wave`.

The reported split was:

| Split | Images |
|---|---:|
| Training | 17,997 |
| Validation | 900 |
| Testing | 2,699 |
| **Total** | **21,596** |

Images were prepared at 224 × 224 resolution. Horizontal flipping was disabled because it can change the label of directional gestures such as left and right.

### Phase 4 — Face data and embeddings

The custom registered-user face preprocessing report records 40 images:

| Registered identity | Images |
|---|---:|
| Dakshu | 12 |
| Hasini | 9 |
| Meghana | 11 |
| Raziya | 8 |
| **Total** | **40** |

All 40 images were processed successfully. The FaceNet embedding report records 40 successful embeddings, 0 failures, and 512 dimensions per embedding. The Phase 6B gallery report later records 60 candidate images and 60 successful embeddings:

| Identity | Phase 6B gallery images |
|---|---:|
| Dakshu | 12 |
| Hasini | 9 |
| Meghana | 31 |
| Raziya | 8 |
| **Total** | **60** |

The Phase 6B report identifies MTCNN as the detector and InceptionResnetV1 pretrained on VGGFace2 as the embedding model.

## 6. Gesture Model Development

### EfficientNet-B0 image classifier

The Phase 3E training report records:

- Model: EfficientNet-B0.
- Classes: 9.
- Training images: 17,997.
- Validation images: 900.
- Test images: 2,699.
- Best validation accuracy: 100.00%.
- Test accuracy: 99.93% (reported value: 0.99925898).
- Macro precision: 99.93%.
- Macro recall: 99.93%.
- Macro F1-score: 99.93%.

These are the reported image test-set metrics and should not be confused with live webcam trial accuracy.

### Webcam gesture dataset

Phase 5J records collection of 1,800 webcam gesture images: 200 per class across nine gesture classes. Phase 5K audited the collection and reported 1,800 valid images, with 102 duplicate groups (204 duplicate images) for review. Phase 5L created a temporal block split with 1,260 training, 270 validation and 270 test images.

Phase 5M reports 100% test accuracy for the webcam EfficientNet-B0 model on its 270-image test split.

### Temporal gesture model

Phase 5Q collected 270 sequences, 30 per gesture, with 30 frames per sequence (8,100 frames total). Phase 5Q.5 split these into 189 training, 36 validation and 45 test sequences. EfficientNet-B0 extracted 1,280-dimensional frame features; a two-layer BiLSTM with hidden size 128 and dropout 0.30 was trained on the temporal features.

Phase 5Q.6B reports 100% test accuracy on 45 test sequences. This is a sequence test split result, not a claim of generalization to every camera, person or environment.

### Controlled live gesture validation

The reports include multiple controlled webcam evaluations. The later full nine-gesture Phase 5Q.10 report records:

- 45 planned and completed trials (5 per gesture).
- 44 correct trials.
- Overall accuracy: 97.78%.
- Macro precision: 98.15%.
- Macro recall: 97.78%.
- Macro F1-score: 97.76%.
- Average confidence: 92.76%.

The targeted Phase 5Q.9 left/up validation records 17 correct out of 20 trials (85.00%). These are controlled webcam-session results and are reported separately from the image/sequence test-split metrics.

## 7. Face Recognition Threshold Evaluation

The Phase 4D/4E reports evaluate face embeddings using same-identity and different-identity comparisons.

Phase 4E records:

- 185 same-identity comparisons.
- 595 different-identity comparisons.
- Equal Error Rate (EER) threshold: 0.72.
- EER: approximately 0.522%.
- Best balanced threshold: 0.73.
- Best balanced accuracy: approximately 99.56%.
- At threshold 0.73, FAR: approximately 0.336% and FRR: approximately 0.541%.

These are face-embedding threshold-analysis results from the reported comparison set; they are not the overall multimodal authentication metrics.

## 8. Integrated Authentication Workflow

The integrated application is represented by `src/phase6e_integrated_authentication.py`, supported by the face, liveness and gesture scripts.

At a high level, the workflow is:

1. Capture frames from the camera.
2. Detect and identify the face against the registered-user gallery.
3. Run the liveness check.
4. Detect/track the hand and classify the gesture.
5. Compare the predicted gesture with the registered gesture assigned to the identified user.
6. Apply the confidence threshold and authentication rules.
7. Grant access only when the required checks pass; otherwise deny access.
8. Record the decision for reporting and dashboard evaluation.

### Registered-user gesture mapping

The Phase 6F metrics report records this mapping:

| Registered user | Required gesture |
|---|---|
| Dakshu | forward |
| Hasini | wave |
| Meghana | backward |
| Raziya | anticlockwise |

The reported gesture-confidence threshold is `0.60`.

## 9. Phase 6F Authentication Evaluation

The Phase 6F metrics report records 12,400 evaluation records. The reported metrics are:

| Metric | Result |
|---|---:|
| Accuracy / decision agreement | **95.42%** |
| Precision (GRANTED) | **77.88%** |
| Recall (GRANTED) | **100.00%** |
| F1-score (GRANTED) | **87.57%** |
| False Acceptance Rate (FAR) | **5.46%** |
| False Rejection Rate (FRR) | **0.00%** |

### Access counts

| Decision | Recorded | Expected by policy |
|---|---:|---:|
| GRANTED | 2,568 | 2,000 |
| DENIED | 9,832 | 10,400 |
| **Total** | **12,400** | **12,400** |

### Confusion matrix

| | Expected GRANTED | Expected DENIED |
|---|---:|---:|
| Recorded GRANTED | TP = 2,000 | FP = 568 |
| Recorded DENIED | FN = 0 | TN = 9,832 |

The expected decision is derived from the policy conditions recorded in the metrics report: registered identity, face status `MATCH`, liveness passed, identity-specific gesture match, and gesture confidence at or above 0.60.

**Data provenance note:** The Phase 6F JSON report labels the source as `Live webcam captures`. The same report records `missing_timestamps: 12400`, meaning every timestamp field is blank. The report values are reproduced here as recorded; the absence of timestamps means the README cannot independently establish the capture time or independently verify the provenance of every row. The metrics compare recorded access decisions with policy-derived expected decisions; they should be interpreted according to that evaluation method.

## 10. Dashboard

The dashboard file is:

`src/hybrid_auth_dashboard.html`

The dashboard presents the Phase 6F evaluation metrics and visual summaries. The four circular metric gauges were enlarged:

- Desktop gauge size: 176 × 176 px.
- Small-screen gauge size: 164 × 164 px.

The four displayed core metrics are Accuracy (95.42%), Precision (77.88%), Recall (100.00%) and F1-score (87.57%). The dashboard's metric cards and charts are reporting UI; they do not change the face, liveness or gesture model checkpoints.

## 11. Reports and Results Directories

The reports archive is organized by phase:

- `reports/phase1/` — environment and dataset audit.
- `reports/phase2/` — duplicate analysis, cleaning manifests, quarantine and leakage verification.
- `reports/phase3/` — gesture dataset audits, preprocessing, training and validation.
- `reports/phase4/` — face dataset preprocessing, embedding generation, similarity evaluation and threshold analysis.
- `reports/phase5/` — custom/webcam gesture collection, training, temporal modelling and controlled live validation.
- `reports/phase6/` — face gallery, live face/liveness/integrated authentication logs and Phase 6F evaluation.

The `results/` directory contains generated face and gesture artifacts such as embeddings, metadata, model metrics, confusion matrices, classification reports, training histories and temporal features.

## 12. Setup and Running

### Requirements

- Windows environment (the Phase 1 environment report records Windows 11).
- Python (the Phase 1 environment report records Python 3.13.14).
- Webcam for live face, liveness and gesture capture.
- Project dependencies listed in `requirements.txt`.
- The project virtual environments `.venv/` and `.facenet_venv/`.

### Install dependencies

From the project root in PowerShell:

```powershell
# Activate the main project environment
.\.venv\Scripts\Activate.ps1

# Install the dependencies listed by the project
pip install -r requirements.txt
```

If the face-recognition dependencies are maintained in the separate FaceNet environment, activate that environment when running the face-specific scripts:

```powershell
.\.facenet_venv\Scripts\Activate.ps1
```

### Run the integrated authentication application

From the project root:

```powershell
python .\src\phase6e_integrated_authentication.py
```

The application requires the configured model files, registered face gallery, datasets/results referenced by the script, and an available camera. If the script uses a different environment or working directory in your local setup, follow its configured paths.

### Open the dashboard

Open this file in a browser:

```text
src/hybrid_auth_dashboard.html
```

The dashboard is a static HTML page; it can be opened with Chrome or Microsoft Edge.

### Recalculate Phase 6F metrics

The project contains these Phase 6F scripts:

- `src/phase6f_calculate_metrics.py`
- `src/phase6f_evaluate_system.py`
- `src/phase6f_live_dashboard.py`

Run the specific script whose input/output paths match the evaluation file you intend to analyze. Check its configuration before execution so it reads the intended Phase 6 CSV and writes to the correct reports/results location.

## 13. Final Project Outcome

The project progressed from dataset audits and preprocessing to separate face and gesture models, temporal gesture modelling, controlled webcam validation, liveness checking and integrated face-plus-gesture authentication.

The report archive documents:
- A cleaned HandNavigation dataset with duplicate/leakage verification.
- Face embeddings and a four-user FaceNet gallery.
- EfficientNet-B0 gesture classification across nine gesture classes.
- BiLSTM temporal gesture classification using 30-frame sequences.
- Controlled live gesture validation, including the 45-trial full gesture run.
- An integrated authentication workflow with identity-specific gesture requirements and liveness checking.
- A Phase 6F report containing 12,400 records and the metrics listed above.
- A dashboard for presenting the final evaluation metrics.

The final system is a prototype authentication framework. Its evaluation figures should always be quoted with their corresponding evaluation protocol and source report, rather than combining image test-set, sequence test-set, controlled webcam-session and integrated decision metrics into one accuracy figure.

## 14. Key Files

| File | Purpose |
|---|---|
| `src/phase1_dataset_audit.py` | Dataset inventory and audit |
| `src/phase2_duplicate_analysis.py` | Duplicate and leakage analysis |
| `src/phase2c_safe_cleaning.py` | Safe clean/quarantine workflow |
| `src/phase2d_verify_clean_dataset.py` | Clean dataset verification |
| `src/phase3e_train_gesture_classifier.py` | EfficientNet-B0 gesture training |
| `src/phase3f_validate_gesture_model.py` | Gesture model validation |
| `src/phase4c_generate_face_embeddings.py` | Face embedding generation |
| `src/phase4d_evaluate_face_embeddings.py` | Face embedding evaluation |
| `src/phase4e_face_threshold_analysis.py` | Face threshold analysis |
| `src/phase5q6b_train_bilstm.py` | BiLSTM temporal gesture training |
| `src/phase5q10_full_live_validation.py` | Full controlled live gesture validation |
| `src/phase6b_build_face_gallery.py` | Registered-user face gallery |
| `src/phase6d_live_liveness_check.py` | Liveness check |
| `src/phase6e_integrated_authentication.py` | Integrated authentication |
| `src/phase6f_evaluate_system.py` | Phase 6F evaluation |
| `src/phase6f_calculate_metrics.py` | Phase 6F metric calculation |
| `src/phase6f_live_dashboard.py` | Phase 6F dashboard/logging |
| `src/hybrid_auth_dashboard.html` | Evaluation dashboard |
| `requirements.txt` | Python dependencies |

---
