"""DriveGuard Interlock - camera (drunk+drug) THEN reaction/memory game.
Car starts ONLY if camera is clean AND game is passed (strictest)."""

import os, time, threading, collections, random, urllib.request
import numpy as np, cv2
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
PUPIL_CALIB_SEC = 3.0
PUPIL_DILATED, PUPIL_CONSTRICTED = 1.40, 0.60
CAMERA_CHECK_SEC = 10.0  # how long the camera watches before deciding
BRIGHTEN_TARGET = 90
L_IRIS_C, R_IRIS_C = 468, 473
L_IRIS_RING, R_IRIS_RING = [469, 470, 471, 472], [474, 475, 476, 477]
# game
W, H = 640, 480
TILES = {1: (170, 150), 2: (470, 150), 3: (170, 330), 4: (470, 330)}
TILE_R = 90
ROUNDS = [3, 4, 5]
FLASH_ON, FLASH_GAP = 0.55, 0.25
RESPONSE_LIMIT = 8.0
PASS_ROUNDS = 2
AVG_TAP_LIMIT = 1.8


def ensure_model():
    """Download the MediaPipe face model the first time the program runs."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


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


def to_features(lms):
    """Turn 478 face landmarks into 956 numbers, centred and scaled so distance to the camera does not matter."""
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


def pupil_ratio(frame, pts_px, c, ring):
    """Estimate pupil size as a fraction of iris size, or None if the eye is not clear enough."""
    cx, cy = pts_px[c]
    ir = float(np.mean([np.linalg.norm(pts_px[i] - pts_px[c]) for i in ring]))
    if ir < 3:
        return None
    R = int(round(ir))
    h, w = frame.shape[:2]
    x0, y0 = max(0, int(cx) - R), max(0, int(cy) - R)
    x1, y1 = min(w, int(cx) + R), min(h, int(cy) + R)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return None
    g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lcx, lcy = int(cx) - x0, int(cy) - y0
    mask = np.zeros(g.shape, np.uint8)
    cv2.circle(mask, (lcx, lcy), R, 255, -1)
    vals = g[mask > 0]
    if vals.size < 20:
        return None
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((g <= t) & (mask > 0)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    a = cv2.contourArea(max(cnts, key=cv2.contourArea))
    if a < 3 or a > 0.7 * np.pi * ir * ir:
        return None
    return float(np.sqrt(a / np.pi)) / ir


class Voice:
    """Speak warnings in the background so the camera does not freeze."""

    def __init__(self, rate=165):
        import pyttsx3

        self._p = pyttsx3
        self.rate = rate
        self._lock = threading.Lock()
        self._sp = False
        self._last = 0.0

    def say(self, text, cooldown=6):
        """Speak the text, unless a warning was spoken a moment ago."""
        now = time.time()
        if self._sp or now - self._last < cooldown:
            return
        self._last = now
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text):
        """Do the actual speaking (runs in its own thread)."""
        with self._lock:
            self._sp = True
            try:
                e = self._p.init()
                e.setProperty("rate", self.rate)
                e.say(text)
                e.runAndWait()
                e.stop()
            except Exception:
                pass
            finally:
                self._sp = False


def camera_check(voice):
    """Watch the driver for CAMERA_CHECK_SEC. Return True if impairment detected."""
    clf = None
    drunk_col = 1
    if os.path.exists(MODEL_FILE):
        import joblib

        clf = joblib.load(MODEL_FILE)
        drunk_col = list(clf.classes_).index(1)
    ensure_model()
    lm = make_landmarker()
    cap = cv2.VideoCapture(0)
    probs = collections.deque(maxlen=15)
    pupil_hist = collections.deque(maxlen=20)
    calib = []
    base = None
    start = time.time()
    last_ts = -1
    flagged = False
    reason = ""
    while time.time() - start < CAMERA_CHECK_SEC:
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
        dtxt = "drunk: --"
        ptxt = "pupil: --"
        local = []
        if res.face_landmarks:
            lms = res.face_landmarks[0]
            pts_px = np.array([(p.x * w, p.y * h) for p in lms])
            if clf is not None:
                f = to_features(lms)
                if f is not None:
                    p = float(clf.predict_proba([f])[0][drunk_col])
                    probs.append(p)
                    avg = sum(probs) / len(probs)
                    dtxt = f"drunk prob {avg:.2f}"
                    if avg >= DRUNK_THRESHOLD:
                        local.append("DRUNK")
            rs = [
                x
                for x in (
                    pupil_ratio(frame, pts_px, L_IRIS_C, L_IRIS_RING),
                    pupil_ratio(frame, pts_px, R_IRIS_C, R_IRIS_RING),
                )
                if x is not None
            ]
            if rs:
                r = float(np.mean(rs))
                if base is None:
                    calib.append(r)
                    ptxt = f"calibrating {now-start:0.0f}/{PUPIL_CALIB_SEC:0.0f}s"
                    if now - start > PUPIL_CALIB_SEC and len(calib) > 10:
                        base = float(np.median(calib))
                else:
                    abn = r > base * PUPIL_DILATED or r < base * PUPIL_CONSTRICTED
                    pupil_hist.append(abn)
                    ptxt = f"pupil {r:.2f} (base {base:.2f})"
                    if len(pupil_hist) >= 20 and sum(pupil_hist) / len(pupil_hist) > 0.6:
                        local.append("DRUG?")
                for ci in (L_IRIS_C, R_IRIS_C):
                    cv2.circle(frame, tuple(pts_px[ci].astype(int)), 3, (0, 255, 255), -1)
        if local:
            flagged = True
            reason = ", ".join(local)
        banner = "CHECKING..." if not flagged else "IMPAIRMENT: " + reason
        color = (0, 165, 255) if not flagged else (0, 0, 255)
        cv2.rectangle(frame, (0, 0), (w, 50), color, -1)
        cv2.putText(frame, banner, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"{dtxt}   {ptxt}", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(
            frame,
            f"time {CAMERA_CHECK_SEC-(now-start):0.0f}s (ESC skip)",
            (15, H - 20 if h >= H else h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        cv2.imshow("DriveGuard - Camera Check", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyWindow("DriveGuard - Camera Check")
    return flagged, reason


# ---- game ----
click_pos = {"p": None}


def on_mouse(e, x, y, f, p):
    """Remember where the player clicked."""
    if e == cv2.EVENT_LBUTTONDOWN:
        click_pos["p"] = (x, y)


def tile_at(pt):
    """Return the tile under a click, if any."""
    if pt is None:
        return None
    for tid, (cx, cy) in TILES.items():
        if (pt[0] - cx) ** 2 + (pt[1] - cy) ** 2 <= TILE_R**2:
            return tid
    return None


def gdraw(frame, lit=None, msg="", sub=""):
    """Draw the four game tiles."""
    frame[:] = (30, 30, 30)
    for tid, (cx, cy) in TILES.items():
        col = (0, 220, 0) if lit == tid else (60, 60, 60)
        cv2.circle(frame, (cx, cy), TILE_R, col, -1)
        cv2.circle(frame, (cx, cy), TILE_R, (200, 200, 200), 2)
        cv2.putText(frame, str(tid), (cx - 15, cy + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    if msg:
        cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if sub:
        cv2.putText(frame, sub, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)


def gshow(win, frame, sec, lit=None, msg="", sub=""):
    """Keep a game screen visible for some seconds."""
    end = time.time() + sec
    while time.time() < end:
        gdraw(frame, lit, msg, sub)
        cv2.imshow(win, frame)
        if cv2.waitKey(20) & 0xFF == 27:
            return False
    return True


def play_game():
    """Sequence game: repeat the order in which the tiles light up."""
    win = "DriveGuard - Start Gate"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    frame = np.zeros((H, W, 3), np.uint8)
    gshow(win, frame, 2.5, msg="Watch the sequence, then repeat it.", sub="Pass to start. ESC quits.")
    passed_rounds = 0
    taps = []
    for rnd, length in enumerate(ROUNDS, 1):
        seq = [random.randint(1, 4) for _ in range(length)]
        gshow(win, frame, 0.8, msg=f"Round {rnd}: watch...")
        for tid in seq:
            if not gshow(win, frame, FLASH_ON, lit=tid, msg=f"Round {rnd}: watch..."):
                return None
            if not gshow(win, frame, FLASH_GAP, msg=f"Round {rnd}: watch..."):
                return None
        entered = []
        click_pos["p"] = None
        start = time.time()
        last = start
        while len(entered) < length:
            gdraw(
                frame,
                msg=f"Round {rnd}: repeat! ({len(entered)}/{length})",
                sub=f"Time: {max(0,RESPONSE_LIMIT-(time.time()-start)):.0f}s",
            )
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                return None
            if time.time() - start > RESPONSE_LIMIT:
                break
            t = tile_at(click_pos["p"])
            if t is not None:
                entered.append(t)
                taps.append(time.time() - last)
                last = time.time()
                click_pos["p"] = None
                gshow(win, frame, 0.15, lit=t)
        if entered == seq:
            passed_rounds += 1
        gshow(win, frame, 1.0, msg=("Correct!" if entered == seq else "Wrong"), sub=f"{entered} / {seq}")
    avg = sum(taps) / len(taps) if taps else 999
    ok = passed_rounds >= PASS_ROUNDS and avg <= AVG_TAP_LIMIT
    cv2.destroyWindow(win)
    return ok, passed_rounds, avg


def final_screen(text, color):
    """Show whether the car may start."""
    f = np.zeros((H, W, 3), np.uint8)
    f[:] = color
    cv2.putText(f, text, (40, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    cv2.imshow("DriveGuard - Result", f)
    cv2.waitKey(4000)
    cv2.destroyAllWindows()


def main():
    """Unlock the car only if the camera check is clean and the game is passed."""
    voice = Voice()
    print("Step 1: camera check...")
    cam_flag, reason = camera_check(voice)
    print("Camera:", "IMPAIRMENT (" + reason + ")" if cam_flag else "clean")
    print("Step 2: reaction/memory game...")
    g = play_game()
    game_passed = bool(g and g[0])
    print("Game:", "passed" if game_passed else "failed", g)
    if cam_flag or not game_passed:
        why = reason if cam_flag else "failed reaction/memory test"
        voice.say("You are not fit to drive. Engine locked.")
        final_screen("LOCKED - NOT FIT TO DRIVE", (0, 0, 120))
        print("RESULT: LOCKED -", why)
    else:
        voice.say("All checks passed. You may start.")
        final_screen("PASS - CAR CAN START", (0, 100, 0))
        print("RESULT: START - all checks passed")


if __name__ == "__main__":
    main()
