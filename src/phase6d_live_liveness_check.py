#!/usr/bin/env python
"""Phase 6D v3: calibrated screen-direction head-turn challenge.

Run from project root with the GUI-enabled .venv:
    python src\\phase6d_live_liveness_check_v3.py

Prototype only; not a security-grade anti-spoof system.
"""
from __future__ import annotations
import csv, random, time
from datetime import datetime
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / 'models' / 'liveness' / 'face_landmarker.task'
REPORT_DIR = ROOT / 'reports' / 'phase6'
CAMERA_INDEX = 0
BASELINE_SECONDS = 1.8
CALIBRATION_TURN_SECONDS = 2.0
CHALLENGE_TURN_SECONDS = 2.5
RETURN_TIMEOUT_SECONDS = 5.0
MIN_DELTA = 0.10
RETURN_TOLERANCE = 0.13
WINDOW_SIZE = 5
MIN_SAMPLES = 8


def nose_offset(landmarks):
    try:
        nose = float(landmarks[1].x)
        a, b = float(landmarks[33].x), float(landmarks[263].x)
        width = abs(b-a)
        if width < 1e-4:
            return None
        return (nose - (a+b)/2) / width
    except (IndexError, AttributeError, TypeError, ValueError):
        return None


def make_landmarker():
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1, min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5, min_tracking_confidence=0.5)
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def read_value(landmarker, frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
    if not result.face_landmarks:
        return None
    value = nose_offset(result.face_landmarks[0])
    return value if value is not None and np.isfinite(value) else None


def draw(frame, text, color=(0, 255, 255)):
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(frame, 'Q/ESC: quit', (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240,240,240), 1, cv2.LINE_AA)
    cv2.imshow('Phase 6D - Calibrated Liveness', frame)


def capture_window(cap, landmarker, timestamp_ms, seconds, label):
    values=[]; end=time.monotonic()+seconds
    while time.monotonic()<end:
        ok, frame=cap.read()
        if not ok: continue
        timestamp_ms += 33
        val=read_value(landmarker, frame, timestamp_ms)
        if val is not None: values.append(val)
        draw(frame, label)
        key=cv2.waitKey(1)&0xFF
        if key in (ord('q'),ord('Q'),27): return values, timestamp_ms, True
    return values, timestamp_ms, False


def center_baseline(cap, landmarker, timestamp_ms):
    vals, timestamp_ms, quit_requested = capture_window(
        cap, landmarker, timestamp_ms, BASELINE_SECONDS, 'Look straight at the camera')
    if quit_requested: return None, timestamp_ms, True
    if len(vals)<MIN_SAMPLES: return None, timestamp_ms, False
    return float(np.median(vals)), timestamp_ms, False


def peak_delta(values, baseline):
    if not values: return 0.0
    smooth=[]
    for i in range(len(values)):
        chunk=values[max(0,i-WINDOW_SIZE+1):i+1]
        smooth.append(float(np.median(chunk))-baseline)
    return max(smooth, key=lambda x: abs(x))


def calibrate_direction(cap, landmarker, timestamp_ms, screen_direction):
    print(f'Calibration: turn toward SCREEN {screen_direction}, hold, then return to center.')
    baseline, timestamp_ms, quit_requested = center_baseline(cap, landmarker, timestamp_ms)
    if quit_requested: return None, timestamp_ms, True
    if baseline is None:
        print('Calibration failed: face was not detected steadily. Try better lighting/distance.')
        return None, timestamp_ms, False
    vals, timestamp_ms, quit_requested = capture_window(
        cap, landmarker, timestamp_ms, CALIBRATION_TURN_SECONDS,
        f'CALIBRATION: turn toward SCREEN {screen_direction}')
    if quit_requested: return None, timestamp_ms, True
    delta=peak_delta(vals, baseline)
    print(f'Calibration {screen_direction}: measured delta {delta:+.3f}')
    # Wait for user to return before the next phase; collect center values.
    print('Return to center.')
    _, timestamp_ms, quit_requested = capture_window(
        cap, landmarker, timestamp_ms, 1.3, 'Return to center')
    return delta, timestamp_ms, quit_requested


def main():
    if not MODEL_PATH.is_file():
        print('ERROR: MediaPipe model not found:', MODEL_PATH); return 2
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report=REPORT_DIR / f"phase6d_liveness_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    cap=cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened(): print('ERROR: Could not open webcam.'); return 2
    landmarker=None; attempts=[]; timestamp_ms=int(time.monotonic()*1000)
    try:
        landmarker=make_landmarker()
        cv2.namedWindow('Phase 6D - Calibrated Liveness', cv2.WINDOW_NORMAL)
        print('='*68); print('PHASE 6D - DIRECTION-CHECKED CHALLENGE (V3)'); print('='*68)
        print('First, calibrate LEFT and RIGHT. Follow the on-screen direction carefully.')
        print('Press SPACE to begin calibration. Q/ESC quits. Basic prototype only.')
        while True:
            ok, frame=cap.read()
            if not ok: print('ERROR: Webcam frame unavailable.'); break
            draw(frame, 'SPACE: calibrate | Q/ESC: quit', (255,255,255))
            key=cv2.waitKey(1)&0xFF
            if key in (ord('q'),ord('Q'),27): return 0
            if key==32: break
        left_delta, timestamp_ms, quit_requested=calibrate_direction(cap,landmarker,timestamp_ms,'LEFT')
        if quit_requested: return 0
        right_delta, timestamp_ms, quit_requested=calibrate_direction(cap,landmarker,timestamp_ms,'RIGHT')
        if quit_requested: return 0
        if left_delta is None or right_delta is None or abs(left_delta)<MIN_DELTA or abs(right_delta)<MIN_DELTA or left_delta*right_delta>=0:
            print('\nCALIBRATION FAILED: LEFT/RIGHT were not clearly detected with opposite signs.')
            print('No challenge attempts were run. Improve lighting, keep face visible, and rerun.')
            return 1
        direction_sign={'LEFT': 1 if left_delta>0 else -1, 'RIGHT': 1 if right_delta>0 else -1}
        print(f'Calibration successful: LEFT sign={direction_sign["LEFT"]:+d}; RIGHT sign={direction_sign["RIGHT"]:+d}')
        print('Press SPACE in the camera window for each randomized challenge; Q/ESC quits.')
        while True:
            ok, frame=cap.read()
            if not ok: break
            draw(frame,'SPACE: start challenge | Q/ESC: quit',(255,255,255))
            key=cv2.waitKey(1)&0xFF
            if key in (ord('q'),ord('Q'),27): break
            if key!=32: continue
            attempt_id=len(attempts)+1; direction=random.choice(['LEFT','RIGHT'])
            baseline,timestamp_ms,quit_requested=center_baseline(cap,landmarker,timestamp_ms)
            if quit_requested: break
            if baseline is None:
                row={'timestamp':datetime.now().isoformat(timespec='seconds'),'attempt':attempt_id,'direction':direction,'baseline_samples':0,'turn_delta':'','direction_correct':False,'returned_to_center':False,'passed':False,'reason':'unstable_baseline'}
                attempts.append(row); print('LIVENESS FAILED: face not stable at baseline'); continue
            print(f'Attempt {attempt_id}: turn toward SCREEN {direction}, hold, then return to center.')
            vals,timestamp_ms,quit_requested=capture_window(cap,landmarker,timestamp_ms,CHALLENGE_TURN_SECONDS,f'TURN TOWARD SCREEN {direction}')
            if quit_requested: break
            delta=peak_delta(vals,baseline)
            turn_detected=abs(delta)>=MIN_DELTA
            direction_correct=bool(turn_detected and np.sign(delta)==direction_sign[direction])
            returned=False
            if direction_correct:
                print('Correct direction detected. Return to center.')
                deadline=time.monotonic()+RETURN_TIMEOUT_SECONDS; center_vals=[]
                while time.monotonic()<deadline:
                    ok,frame=cap.read()
                    if not ok: continue
                    timestamp_ms+=33; value=read_value(landmarker,frame,timestamp_ms)
                    if value is not None:
                        center_vals.append(value)
                        if len(center_vals)>WINDOW_SIZE: center_vals.pop(0)
                        if len(center_vals)>=WINDOW_SIZE and abs(float(np.median(center_vals))-baseline)<=RETURN_TOLERANCE:
                            returned=True; break
                    draw(frame,'Return face to center')
                    key=cv2.waitKey(1)&0xFF
                    if key in (ord('q'),ord('Q'),27): return 0
            passed=bool(turn_detected and direction_correct and returned)
            reason='correct_direction_and_return' if passed else ('wrong_direction' if turn_detected and not direction_correct else ('return_not_detected' if direction_correct else 'turn_not_detected'))
            color=(0,200,0) if passed else (0,0,255)
            print('LIVENESS PASSED' if passed else 'LIVENESS FAILED')
            print(f'Requested={direction}; delta={delta:+.3f}; turn={turn_detected}; direction_correct={direction_correct}; returned={returned}')
            attempts.append({'timestamp':datetime.now().isoformat(timespec='seconds'),'attempt':attempt_id,'direction':direction,'baseline_samples':'stable','turn_delta':f'{delta:.6f}','direction_correct':direction_correct,'returned_to_center':returned,'passed':passed,'reason':reason})
            end=time.monotonic()+1.0
            while time.monotonic()<end:
                ok,frame=cap.read()
                if not ok: break
                draw(frame,'LIVENESS PASSED' if passed else 'LIVENESS FAILED',color)
                if cv2.waitKey(1)&0xFF in (ord('q'),ord('Q'),27): return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}'); return 1
    finally:
        cap.release(); cv2.destroyAllWindows()
        if landmarker is not None: landmarker.close()
        try:
            with report.open('w',newline='',encoding='utf-8') as f:
                fields=['timestamp','attempt','direction','baseline_samples','turn_delta','direction_correct','returned_to_center','passed','reason']
                writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(attempts)
            print('\nAttempts recorded:',len(attempts)); print('Report:',report)
        except Exception as exc: print('WARNING: Could not save report:',exc)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
