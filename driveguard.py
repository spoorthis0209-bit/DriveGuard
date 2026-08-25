"""DriveGuard - alcohol (trained model) + drug-impairment (pupils) + live voice alert."""
import os, time, threading, collections, urllib.request
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_FILE = "drunk_model.joblib"
DRUNK_THRESHOLD = 0.60
SUSTAIN_FRAMES = 30   # ~2 seconds; ignores blinks/flickers
SMOOTH_WINDOW = 15
PUPIL_CALIB_SEC = 3.0
PUPIL_DILATED = 1.40
PUPIL_CONSTRICTED = 0.60
PUPIL_WINDOW = 20
ALERT_COOLDOWN = 8
BRIGHTEN_TARGET = 90
L_IRIS_C, R_IRIS_C = 468, 473
L_IRIS_RING = [469, 470, 471, 472]
R_IRIS_RING = [474, 475, 476, 477]

def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading face landmark model (~3 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")

def make_landmarker():
    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH,
                                 delegate=mp_python.BaseOptions.Delegate.CPU)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3)
    return vision.FaceLandmarker.create_from_options(opts)

def landmarks_to_features(lms):
    pts = np.array([(p.x, p.y) for p in lms], dtype=np.float64)
    pts -= pts.mean(axis=0)
    d = np.linalg.norm(pts[33] - pts[263])
    if d < 1e-6:
        return None
    pts /= d
    return pts.flatten()

def brighten(img):
    m = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if m >= BRIGHTEN_TARGET:
        return img
    return cv2.convertScaleAbs(img, alpha=min(BRIGHTEN_TARGET / (m + 1e-6), 3.0), beta=15)

def pupil_iris_ratio(frame_bgr, pts_px, center_idx, ring_idx):
    cx, cy = pts_px[center_idx]
    iris_r = float(np.mean([np.linalg.norm(pts_px[i] - pts_px[center_idx]) for i in ring_idx]))
    if iris_r < 3:
        return None
    R = int(round(iris_r))
    h, w = frame_bgr.shape[:2]
    x0, y0 = max(0, int(cx) - R), max(0, int(cy) - R)
    x1, y1 = min(w, int(cx) + R), min(h, int(cy) + R)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    lcx, lcy = int(cx) - x0, int(cy) - y0
    iris_mask = np.zeros(gray.shape, np.uint8)
    cv2.circle(iris_mask, (lcx, lcy), R, 255, -1)
    vals = gray[iris_mask > 0]
    if vals.size < 20:
        return None
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((gray <= t) & (iris_mask > 0)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    iris_area = np.pi * iris_r * iris_r
    if area < 3 or area > 0.7 * iris_area:
        return None
    return float(np.sqrt(area / np.pi)) / iris_r

class Voice:
    def __init__(self, rate=165):
        import pyttsx3
        self._p = pyttsx3; self.rate = rate
        self._lock = threading.Lock(); self._speaking = False; self._last = 0.0
    def say(self, text, cooldown):
        now = time.time()
        if self._speaking or now - self._last < cooldown:
            return
        self._last = now
        threading.Thread(target=self._run, args=(text,), daemon=True).start()
    def _run(self, text):
        with self._lock:
            self._speaking = True
            try:
                e = self._p.init(); e.setProperty("rate", self.rate)
                e.say(text); e.runAndWait(); e.stop()
            except Exception:
                pass
            finally:
                self._speaking = False

def main():
    ensure_model()
    clf = None; drunk_col = 1
    if os.path.exists(MODEL_FILE):
        import joblib
        clf = joblib.load(MODEL_FILE)
        drunk_col = list(clf.classes_).index(1)
        print("Loaded drunk model.")
    else:
        print("No drunk model found. Running pupil part only.")
    lm = make_landmarker()
    cap = cv2.VideoCapture(0)
    voice = Voice()
    probs = collections.deque(maxlen=SMOOTH_WINDOW)
    pupil_hist = collections.deque(maxlen=PUPIL_WINDOW)
    calib_vals = []; pupil_base = None
    start = time.time(); last_ts = -1
    drunk_streak = 0
    print("DriveGuard running. Look at the camera. Press ESC in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1); frame = brighten(frame)
        h, w = frame.shape[:2]; now = time.time()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int((now - start) * 1000), last_ts + 1); last_ts = ts
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        drunk_txt = "drunk: --"; pupil_txt = "pupil: --"; alerts = []
        if res.face_landmarks:
            lms = res.face_landmarks[0]
            pts_px = np.array([(p.x * w, p.y * h) for p in lms])
            if clf is not None:
                feat = landmarks_to_features(lms)
                if feat is not None:
                    p = float(clf.predict_proba([feat])[0][drunk_col])
                    probs.append(p); avg = sum(probs) / len(probs)
                    drunk_txt = f"drunk prob {avg:.2f}"
                    if avg >= DRUNK_THRESHOLD:
                        drunk_streak = drunk_streak + 1
                    else:
                        drunk_streak = 0
                    if drunk_streak >= SUSTAIN_FRAMES:
                        alerts.append("DRUNK")
            rl = pupil_iris_ratio(frame, pts_px, L_IRIS_C, L_IRIS_RING)
            rr = pupil_iris_ratio(frame, pts_px, R_IRIS_C, R_IRIS_RING)
            ratios = [x for x in (rl, rr) if x is not None]
            if ratios:
                ratio = float(np.mean(ratios))
                if pupil_base is None:
                    calib_vals.append(ratio)
                    pupil_txt = f"pupil calibrating {now - start:0.0f}/{PUPIL_CALIB_SEC:0.0f}s"
                    if now - start > PUPIL_CALIB_SEC and len(calib_vals) > 10:
                        pupil_base = float(np.median(calib_vals))
                else:
                    abn = ratio > pupil_base * PUPIL_DILATED or ratio < pupil_base * PUPIL_CONSTRICTED
                    pupil_hist.append(abn); frac = sum(pupil_hist) / len(pupil_hist)
                    kind = "dilated" if ratio > pupil_base else "constricted"
                    pupil_txt = f"pupil {ratio:.2f} (base {pupil_base:.2f})"
                    if len(pupil_hist) >= PUPIL_WINDOW and frac > 0.6:
                        alerts.append(f"DRUG? PUPIL {kind.upper()}")
                for cidx in (L_IRIS_C, R_IRIS_C):
                    cv2.circle(frame, tuple(pts_px[cidx].astype(int)), 3, (0, 255, 255), -1)
        else:
            drunk_txt = "drunk: no face"; pupil_txt = "pupil: no face"
        if alerts:
            banner, color = "NOT FIT TO DRIVE: " + ", ".join(alerts), (0, 0, 255)
            voice.say("You are not fit to drive.", ALERT_COOLDOWN)
        elif res.face_landmarks:
            banner, color = "OK", (0, 180, 0)
        else:
            banner, color = "NO FACE", (128, 128, 128)
        cv2.rectangle(frame, (0, 0), (w, 50), color, -1)
        cv2.putText(frame, banner, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for i, t in enumerate((drunk_txt, pupil_txt)):
            yy = 80 + i * 28
            cv2.putText(frame, t, (15, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(frame, t, (15, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("DriveGuard", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
