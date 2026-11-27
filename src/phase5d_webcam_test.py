import cv2
import time

print("=" * 70)
print("PHASE 5D - WEBCAM AVAILABILITY TEST")
print("=" * 70)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("RESULT: FAIL")
    print("Could not open webcam.")
    raise SystemExit(1)

print("Webcam opened successfully.")
print("Running webcam test for 10 seconds...")
print()

frames = 0
failed_reads = 0
start = time.time()

try:
    while True:
        ret, frame = camera.read()

        if not ret:
            failed_reads += 1
            continue

        frames += 1

        elapsed = time.time() - start

        cv2.putText(
            frame,
            f"Frames: {frames}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Time: {elapsed:.1f}s / 10s",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Phase 5D Webcam Test", frame)

        # Automatically stop after 10 seconds
        if elapsed >= 10:
            break

        # Q can also stop the test early
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    elapsed = time.time() - start
    camera.release()
    cv2.destroyAllWindows()

fps = frames / elapsed if elapsed > 0 else 0

print("=" * 70)
print("PHASE 5D RESULTS")
print("=" * 70)
print(f"Frames captured : {frames}")
print(f"Failed reads    : {failed_reads}")
print(f"Elapsed time    : {elapsed:.2f} seconds")
print(f"Average FPS     : {fps:.2f}")
print()

if frames > 0 and failed_reads == 0:
    print("RESULT: PASS")
    print("Webcam successfully captured continuous frames.")
else:
    print("RESULT: REVIEW")
    print("Webcam opened but some frame reads failed.")

print("=" * 70)