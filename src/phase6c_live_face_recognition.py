#!/usr/bin/env python
"""
Phase 6C: Live webcam FaceNet identity check.

Run this script with the project's .venv. It opens the webcam/GUI in .venv
and starts a persistent FaceNet worker using .facenet_venv, avoiding the
GUI limitation in that environment.

Press SPACE to check the current frame; press Q or ESC to quit.
This is a development test, not a production-grade authentication system.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
GALLERY_PATH = ROOT / "results" / "face" / "phase6_face_gallery_embeddings.npy"
METADATA_PATH = ROOT / "results" / "face" / "phase6_face_gallery_metadata.csv"
FACENET_PYTHON = ROOT / ".facenet_venv" / "Scripts" / "python.exe"
REPORT_DIR = ROOT / "reports" / "phase6"
THRESHOLD = 0.365  # Test candidate; validate with genuine and unknown faces.


def worker_main() -> int:
    """Persistent FaceNet process. JSON requests/responses use stdin/stdout."""
    import csv as worker_csv
    import json as worker_json
    import sys as worker_sys
    from pathlib import Path as WorkerPath

    import numpy as np
    import torch
    from PIL import Image
    # pyrefly: ignore [missing-import]
    from facenet_pytorch import MTCNN, InceptionResnetV1

    root = WorkerPath(__file__).resolve().parent.parent
    gallery_path = root / "results" / "face" / "phase6_face_gallery_embeddings.npy"
    metadata_path = root / "results" / "face" / "phase6_face_gallery_metadata.csv"
    threshold = float(os.environ.get("FACE_DISTANCE_THRESHOLD", THRESHOLD))

    def log(*args):
        print(*args, file=worker_sys.stderr, flush=True)

    try:
        if not gallery_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("Phase 6B gallery files are missing.")
        if not (root / "results" / "face" / "phase6_face_gallery_embeddings.npy").exists():
            raise FileNotFoundError("Face gallery not found.")
        gallery = np.load(gallery_path).astype(np.float32)
        with metadata_path.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(worker_csv.DictReader(f))
        if gallery.ndim != 2 or gallery.shape[1] != 512:
            raise ValueError(f"Expected gallery shape (N, 512), got {gallery.shape}")
        if len(rows) != gallery.shape[0]:
            raise ValueError(f"Gallery/metadata row mismatch: {gallery.shape[0]} vs {len(rows)}")

        rows.sort(key=lambda row: int(row["embedding_index"]))
        identities = [row["identity"] for row in rows]
        if len(set(identities)) < 2:
            raise ValueError("Expected multiple enrolled identities.")
        device = torch.device("cpu")
        log("Loading MTCNN and pretrained FaceNet on CPU...")
        detector = MTCNN(
            image_size=160,
            margin=0,
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            select_largest=True,
            keep_all=False,
            device=device,
        )
        model = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        # Gallery embeddings were already L2-normalized during Phase 6B.
        gallery_norms = np.linalg.norm(gallery, axis=1, keepdims=True)
        gallery = gallery / np.maximum(gallery_norms, 1e-12)
        log(f"Worker ready. Gallery embeddings: {len(rows)}")

        for line in worker_sys.stdin:
            try:
                request = worker_json.loads(line)
                image_path = WorkerPath(request["image_path"])
                with Image.open(image_path) as image_file:
                    image = image_file.convert("RGB")
                face_tensor = detector(image)
                if face_tensor is None:
                    response = {
                        "ok": True, "face_detected": False,
                        "status": "NO_FACE", "identity": "Unknown",
                        "distance": None, "threshold": threshold,
                        "per_identity_distance": {},
                        "message": "No face detected. Adjust lighting/position and try again.",
                    }
                else:
                    with torch.no_grad():
                        embedding = model(face_tensor.unsqueeze(0).to(device)).cpu().numpy()[0]
                    embedding = embedding / max(float(np.linalg.norm(embedding)), 1e-12)
                    distances = 1.0 - np.clip(gallery @ embedding, -1.0, 1.0)

                    # Per identity: average the three closest gallery distances
                    # (or all available if fewer than three) for stability.
                    per_identity = {}
                    for identity in sorted(set(identities)):
                        identity_distances = sorted(
                            float(distances[i]) for i, row in enumerate(rows)
                            if row["identity"] == identity
                        )
                        k = min(3, len(identity_distances))
                        per_identity[identity] = float(sum(identity_distances[:k]) / k)
                    best_identity = min(per_identity, key=per_identity.get)
                    best_distance = per_identity[best_identity]
                    accepted = best_distance <= threshold
                    response = {
                        "ok": True, "face_detected": True,
                        "status": "MATCH" if accepted else "UNKNOWN",
                        "identity": best_identity if accepted else "Unknown",
                        "candidate_identity": best_identity,
                        "distance": best_distance,
                        "threshold": threshold,
                        "per_identity_distance": per_identity,
                        "message": "Threshold match; verify with independent trials." if accepted
                                   else "No identity met the development threshold.",
                    }
                print(worker_json.dumps(response), flush=True)
            except Exception as exc:
                print(worker_json.dumps({
                    "ok": False, "error": f"{type(exc).__name__}: {exc}"
                }), flush=True)
    except Exception as exc:
        log(f"Worker initialization error: {type(exc).__name__}: {exc}")
        return 2
    return 0


def main() -> int:
    if "--worker" in sys.argv:
        return worker_main()

    required = [GALLERY_PATH, METADATA_PATH, FACENET_PYTHON]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("ERROR: Required file(s) missing:")
        for item in missing:
            print("  ", item)
        print("Run this script from the project's src folder or project root; paths are resolved automatically.")
        return 2

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORT_DIR / f"phase6c_live_face_test_{stamp}.csv"

    print("=" * 68)
    print("PHASE 6C - LIVE FACENET FACE RECOGNITION")
    print("=" * 68)
    print("Gallery:", GALLERY_PATH)
    print("FaceNet environment:", FACENET_PYTHON)
    print(f"Development cosine-distance threshold: {THRESHOLD:.2f}")
    print("Controls: SPACE = check current frame | Q or ESC = quit")
    print("Privacy: frames are temporarily saved locally and deleted at exit.")
    print("No gallery, source images, or model checkpoints will be modified.")
    print("\nStarting FaceNet worker; first load may take a little time...")

    worker = None
    cap = None
    attempts = []
    temp_dir = tempfile.TemporaryDirectory(prefix="phase6c_face_")
    try:
        worker = subprocess.Popen(
            [str(FACENET_PYTHON), str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(ROOT),
        )
        # Wait for worker readiness by reading stderr would complicate the
        # protocol; send a short readiness request only after startup delay.
        # The worker emits diagnostics to stderr and will answer each request.
        time.sleep(2.0)
        if worker.poll() is not None:
            print("ERROR: FaceNet worker exited during startup. See messages above.")
            return 2

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Could not open webcam. Check permissions or camera index.")
            return 2

        print("\nWebcam ready. Position your face clearly, then press SPACE.")
        print("For each attempt, wait for the result before pressing SPACE again.")
        cv2.namedWindow("Phase 6C - Live Face Recognition", cv2.WINDOW_NORMAL)

        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Failed to read a webcam frame.")
                break

            display = frame.copy()
            cv2.putText(display, "SPACE: check face | Q/ESC: quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            cv2.imshow("Phase 6C - Live Face Recognition", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key == 32:  # SPACE
                attempt_number = len(attempts) + 1
                frame_path = Path(temp_dir.name) / f"capture_{attempt_number:03d}.jpg"
                if not cv2.imwrite(str(frame_path), frame):
                    print("Could not save temporary frame; skipping this attempt.")
                    continue
                print(f"\nAttempt {attempt_number}: processing captured frame...")
                worker.stdin.write(json.dumps({"image_path": str(frame_path)}) + "\n")
                worker.stdin.flush()
                response_line = worker.stdout.readline()
                if not response_line:
                    print("ERROR: FaceNet worker returned no response.")
                    break
                try:
                    result = json.loads(response_line)
                except json.JSONDecodeError:
                    print("ERROR: Unexpected response from FaceNet worker:", response_line.strip())
                    continue

                timestamp = datetime.now().isoformat(timespec="seconds")
                if not result.get("ok"):
                    print("Inference error:", result.get("error", "unknown error"))
                    attempts.append({
                        "timestamp": timestamp, "attempt": attempt_number,
                        "status": "ERROR", "identity": "", "candidate_identity": "",
                        "distance": "", "threshold": THRESHOLD, "face_detected": "",
                        "per_identity_distance": "", "message": result.get("error", ""),
                    })
                    continue

                identity = result.get("identity", "Unknown")
                status = result.get("status", "ERROR")
                distance = result.get("distance")
                print("Result:", status, "| Identity:", identity)
                if result.get("candidate_identity"):
                    print("Closest candidate:", result["candidate_identity"])
                if distance is not None:
                    print(f"Distance: {distance:.4f} | Threshold: {result.get('threshold', THRESHOLD):.2f}")
                if result.get("per_identity_distance"):
                    print("Per-identity distances:",
                          ", ".join(f"{name}={value:.4f}"
                                    for name, value in result["per_identity_distance"].items()))
                print("Note:", result.get("message", ""))

                # Overlay the most recent decision briefly/on next frame.
                label = f"{identity} ({status})"
                color = (0, 200, 0) if status == "MATCH" else (0, 165, 255)
                cv2.putText(frame, label, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("Phase 6C - Live Face Recognition", frame)
                cv2.waitKey(1)

                attempts.append({
                    "timestamp": timestamp, "attempt": attempt_number,
                    "status": status, "identity": identity,
                    "candidate_identity": result.get("candidate_identity", ""),
                    "distance": "" if distance is None else f"{distance:.6f}",
                    "threshold": result.get("threshold", THRESHOLD),
                    "face_detected": result.get("face_detected", ""),
                    "per_identity_distance": json.dumps(result.get("per_identity_distance", {})),
                    "message": result.get("message", ""),
                })

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if worker is not None:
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
        temp_dir.cleanup()

    fieldnames = [
        "timestamp", "attempt", "status", "identity", "candidate_identity",
        "distance", "threshold", "face_detected", "per_identity_distance", "message",
    ]
    try:
        with report_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(attempts)
        print("\n" + "=" * 68)
        print("PHASE 6C SESSION SUMMARY")
        print("=" * 68)
        print("Attempts recorded:", len(attempts))
        print("Report saved to:", report_path)
        print("Gallery and model checkpoints remain unchanged.")
    except Exception as exc:
        print(f"Could not save report: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

