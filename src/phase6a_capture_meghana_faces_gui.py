from pathlib import Path
from datetime import datetime
import cv2

# Phase 6A alternate capture script:
# Run with the main .venv, which was previously used for webcam validation.
# Face detection/embedding is intentionally performed later in .facenet_venv.

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "raw" / "phase6_live_faces" / "Meghana"
TARGET_IMAGES = 20
CAMERA_INDEX = 0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
existing = sorted(OUTPUT_DIR.glob("meghana_live_*.jpg"))
next_index = len(existing) + 1

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    raise RuntimeError("Could not open webcam. Close other camera applications and retry.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

saved = 0
print("=" * 68)
print("PHASE 6A - CAPTURE MEGHANA FACE IMAGES (GUI CAPTURE ONLY)")
print("=" * 68)
print(f"Output: {OUTPUT_DIR}")
print(f"Goal: {TARGET_IMAGES} additional images")
print("Ensure only your face is in the frame.")
print("Vary head angle and distance slightly between captures.")
print("SPACE = save current frame | Q = quit")
print("These are raw captures; face detection/quality checks will happen later.")
print()

try:
    while saved < TARGET_IMAGES:
        ok, frame = camera.read()
        if not ok:
            print("Could not read webcam frame.")
            break

        display = frame.copy()
        cv2.putText(display, f"Saved: {saved}/{TARGET_IMAGES}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, "SPACE = capture | Q = quit", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("Phase 6A - Meghana Face Capture", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = OUTPUT_DIR / f"meghana_live_{next_index:03d}_{timestamp}.jpg"
            if cv2.imwrite(str(output_path), frame):
                saved += 1
                next_index += 1
                print(f"Saved {saved}/{TARGET_IMAGES}: {output_path.name}")
            else:
                print("Image save failed; try again.")
finally:
    camera.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

print()
print("=" * 68)
print(f"CAPTURE FINISHED: {saved} new image(s) saved.")
print(f"Folder: {OUTPUT_DIR}")
print("Existing images and trained models were not overwritten.")
print("Next: run face detection and embedding checks in .facenet_venv.")
print("=" * 68)
