"""DriveGuard - drunk (model) + drug-category (pupils) + drowsiness (eyes/yawn) + voice."""

import os, time, threading, collections, urllib.request
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_FILE = "drunk_model.joblib"
DRUNK_THRESHOLD = 0.60
SMOOTH_WINDOW = 15
SUSTAIN_FRAMES = 30
PUPIL_CALIB_SEC = 3.0
PUPIL_DILATED = 1.40
PUPIL_CONSTRICTED = 0.60
PUPIL_WINDOW = 20
ALERT_COOLDOWN = 8
BRIGHTEN_TARGET = 90
EAR_CLOSED = 0.18
PERCLOS_FRAMES = 45
PERCLOS_TRIGGER = 0.6
MAR_YAWN = 0.6
YAWN_FRAMES = 15
L_IRIS_C, R_IRIS_C = 468, 473
L_IRIS_RING = [469, 470, 471, 472]
R_IRIS_RING = [474, 475, 476, 477]
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 39, 181, 0, 17]


def ensure_model():
    """Download the MediaPipe face model the first time the program runs."""
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading face landmark model (~3 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


def make_landmarker():
    """Create the MediaPipe face landmark detector."""
    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH, delegate=mp_python.BaseOptions.Delegate.CPU)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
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
    """Lighten dark frames so the face can still be found at night."""
    m = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if m >= BRIGHTEN_TARGET:
        return img
    return cv2.convertScaleAbs(img, alpha=min(BRIGHTEN_TARGET / (m + 1e-6), 3.0), beta=15)


def ear(pts_px, idx):
    """Eye aspect ratio: eye height divided by width. It drops when the eye closes."""
    p = [pts_px[i] for i in idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2.0 * h) if h > 1e-6 else 0.3


def mar(pts_px, idx):
    """Mouth aspect ratio: mouth height divided by width. It rises during a yawn."""
    p = [pts_px[i] for i in idx]
    v = np.linalg.norm(p[4] - p[5])
    h = np.linalg.norm(p[0] - p[1])
    return v / h if h > 1e-6 else 0.0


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
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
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
    a = cv2.contourArea(max(cnts, key=cv2.contourArea))
    if a < 3 or a > 0.7 * np.pi * iris_r * iris_r:
        return None
    return float(np.sqrt(a / np.pi)) / iris_r


class Voice:
    """Speak warnings in the background so the camera does not freeze."""

    def __init__(self, rate=165):
        import pyttsx3

        self._p = pyttsx3
        self.rate = rate
        self._lock = threading.Lock()
        self._speaking = False
        self._last = 0.0

    def say(self, text, cooldown):
        """Speak the text, unless a warning was spoken a moment ago."""
        now = time.time()
        if self._speaking or now - self._last < cooldown:
            return
        self._last = now
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text):
        """Do the actual speaking (runs in its own thread)."""
        with self._lock:
            self._speaking = True
            try:
                e = self._p.init()
                e.setProperty("rate", self.rate)
                e.say(text)
                e.runAndWait()
                e.stop()
            except Exception:
                pass
            finally:
                self._speaking = False


def main():
    """Watch the camera until ESC is pressed and warn when impairment signs last."""
    ensure_model()
    clf = None
    drunk_col = 1
    if os.path.exists(MODEL_FILE):
        import joblib

        clf = joblib.load(MODEL_FILE)
        drunk_col = list(clf.classes_).index(1)
        print("Loaded drunk model.")
    else:
        print("No drunk model found. Running pupil + drowsiness only.")
    lm = make_landmarker()
    cap = cv2.VideoCapture(0)
    voice = Voice()
    probs = collections.deque(maxlen=SMOOTH_WINDOW)
    pupil_hist = collections.deque(maxlen=PUPIL_WINDOW)
    eye_closed_hist = collections.deque(maxlen=PERCLOS_FRAMES)
    calib_vals = []
    pupil_base = None
    start = time.time()
    last_ts = -1
    drunk_streak = 0
    yawn_streak = 0
    print("DriveGuard running. Press ESC in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame = brighten(frame)
        h, w = frame.shape[:2]
        now = time.time()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int((now - start) * 1000), last_ts + 1)
        last_ts = ts
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        drunk_txt = "drunk: --"
        pupil_txt = "pupil: --"
        drowsy_txt = "alert: --"
        alerts = []
        if res.face_landmarks:
            lms = res.face_landmarks[0]
            pts_px = np.array([(p.x * w, p.y * h) for p in lms])
            if clf is not None:
                feat = landmarks_to_features(lms)
                if feat is not None:
                    p = float(clf.predict_proba([feat])[0][drunk_col])
                    probs.append(p)
                    avg = sum(probs) / len(probs)
                    drunk_txt = f"drunk prob {avg:.2f}"
                    drunk_streak = drunk_streak + 1 if avg >= DRUNK_THRESHOLD else 0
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
                    dilated = ratio > pupil_base * PUPIL_DILATED
                    constricted = ratio < pupil_base * PUPIL_CONSTRICTED
                    pupil_hist.append(dilated or constricted)
                    pupil_txt = f"pupil {ratio:.2f} (base {pupil_base:.2f})"
                    if len(pupil_hist) >= PUPIL_WINDOW and sum(pupil_hist) / len(pupil_hist) > 0.6:
                        if dilated:
                            alerts.append("DRUG: possible stimulant-type (dilated)")
                        else:
                            alerts.append("DRUG: possible opioid-type (constricted)")
                for cidx in (L_IRIS_C, R_IRIS_C):
                    cv2.circle(frame, tuple(pts_px[cidx].astype(int)), 3, (0, 255, 255), -1)
            e_avg = (ear(pts_px, L_EYE) + ear(pts_px, R_EYE)) / 2.0
            m_val = mar(pts_px, MOUTH)
            eye_closed_hist.append(1 if e_avg < EAR_CLOSED else 0)
            perclos = sum(eye_closed_hist) / len(eye_closed_hist) if eye_closed_hist else 0
            yawn_streak = yawn_streak + 1 if m_val > MAR_YAWN else 0
            _cl = "CLOSED" if e_avg < EAR_CLOSED else "open"
            drowsy_txt = f"eye {e_avg:.2f} [{_cl}] perclos {perclos:.0%} yawn {m_val:.2f}"
            if len(eye_closed_hist) >= PERCLOS_FRAMES and perclos > PERCLOS_TRIGGER:
                alerts.append("DROWSY: eyes closing")
            if yawn_streak >= YAWN_FRAMES:
                alerts.append("DROWSY: yawning")
        else:
            drunk_txt = "no face"
            pupil_txt = "no face"
            drowsy_txt = "no face"
        big_msg = ""
        if alerts:
            joined = " ".join(alerts)
            if "DRUNK" in joined:
                reason = "DRUNK"
                big_msg = "Driver appears DRUNK"
                voice.say("Warning. Driver appears drunk. Not fit to drive.", ALERT_COOLDOWN)
            elif "DRUG" in joined:
                if "stimulant" in joined:
                    reason = "DRUG (stimulant-type)"
                    big_msg = "Possible DRUG impairment (stimulant-type)"
                else:
                    reason = "DRUG (opioid-type)"
                    big_msg = "Possible DRUG impairment (opioid-type)"
                voice.say("Warning. Possible drug impairment detected.", ALERT_COOLDOWN)
            elif "yawning" in joined:
                reason = "DROWSY (yawning)"
                big_msg = "You look DROWSY - yawning detected"
                voice.say("Warning. You appear drowsy. Please take a break.", ALERT_COOLDOWN)
            else:
                reason = "DROWSY (eyes closing)"
                big_msg = "You look DROWSY - eyes closing"
                voice.say("Warning. You appear drowsy. Please take a break.", ALERT_COOLDOWN)
            banner, color = "NOT FIT TO DRIVE: " + reason, (0, 0, 255)
        elif res.face_landmarks:
            banner, color = "OK", (0, 180, 0)
        else:
            banner, color = "NO FACE", (128, 128, 128)
        cv2.rectangle(frame, (0, 0), (w, 50), color, -1)
        cv2.putText(frame, banner, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if big_msg:
            cv2.rectangle(frame, (0, 50), (w, 95), (0, 0, 200), -1)
            cv2.putText(frame, big_msg, (15, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for i, t in enumerate([drunk_txt, pupil_txt, drowsy_txt]):
            yy = 125 + i * 26
            cv2.putText(frame, t, (15, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(frame, t, (15, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("DriveGuard", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
