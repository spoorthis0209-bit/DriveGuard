"""DriveGuard full check: camera, then one matching game, then a verdict.

1. camera_check() watches the face for 12 seconds and looks for three things:
   - alcohol: a trained classifier on face landmarks
   - drugs: pupils much larger or smaller than at the start of the check
   - drowsiness: eyes closed for long periods, or yawning
2. If something is found, one game measures how strong the impairment seems.
   Alcohol -> reaction game, constricted pupils -> memory game, dilated pupils -> number game.
3. The verdict is "OK TO DRIVE" only when the camera check finds nothing.
"""

import os, time, threading, collections, urllib.request, random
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
DRUNK_THRESHOLD = 0.80
SMOOTH_WINDOW = 15
SUSTAIN_FRAMES = 50
PUPIL_CALIB_SEC = 3.0
PUPIL_DILATED = 1.40
PUPIL_CONSTRICTED = 0.60
PUPIL_WINDOW = 20
CAMERA_SEC = 12.0
BRIGHTEN_TARGET = 90
EAR_CLOSED = 0.10
PERCLOS_FRAMES = 45
PERCLOS_TRIGGER = 0.6
MAR_YAWN = 0.8
YAWN_FRAMES = 15
L_IRIS_C, R_IRIS_C = 468, 473
L_IRIS_RING, R_IRIS_RING = [469, 470, 471, 472], [474, 475, 476, 477]
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 39, 181, 0, 17]
CATS = {
    "dilated": {
        "label": "Stimulant-type (DILATED)",
        "possible": ["methamphetamine", "cocaine", "MDMA/ecstasy", "LSD"],
    },
    "constricted": {
        "label": "Opioid-type (CONSTRICTED)",
        "possible": ["heroin", "morphine", "fentanyl", "codeine"],
    },
}


def ensure_model():
    """Download the MediaPipe face model the first time the program runs."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


def make_lm():
    """Create the MediaPipe face landmark detector."""
    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH, delegate=mp_python.BaseOptions.Delegate.CPU)
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    )


def feats(lms):
    """Turn 478 face landmarks into 956 numbers, centred and scaled so distance to the camera does not matter."""
    p = np.array([(q.x, q.y) for q in lms], dtype=np.float64)
    p -= p.mean(axis=0)
    d = np.linalg.norm(p[33] - p[263])
    return None if d < 1e-6 else (p / d).flatten()


def brighten(img):
    """Lighten dark frames so the face can still be found at night."""
    m = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    return (
        img
        if m >= BRIGHTEN_TARGET
        else cv2.convertScaleAbs(img, alpha=min(BRIGHTEN_TARGET / (m + 1e-6), 3.0), beta=15)
    )


def ear(pp, idx):
    """Eye aspect ratio: eye height divided by width. It drops when the eye closes."""
    p = [pp[i] for i in idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2 * h) if h > 1e-6 else 0.3


def mar(pp, idx):
    """Mouth aspect ratio: mouth height divided by width. It rises during a yawn."""
    p = [pp[i] for i in idx]
    v = np.linalg.norm(p[4] - p[5])
    h = np.linalg.norm(p[0] - p[1])
    return v / h if h > 1e-6 else 0.0


def pupil_ratio(frame, pp, c, ring):
    """Estimate pupil size as a fraction of iris size, or None if the eye is not clear enough."""
    cx, cy = pp[c]
    ir = float(np.mean([np.linalg.norm(pp[i] - pp[c]) for i in ring]))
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
    """Watch the driver for 12 seconds and report signs of alcohol, drugs or drowsiness."""
    ensure_model()
    clf = None
    dc = 1
    if os.path.exists(MODEL_FILE):
        import joblib

        clf = joblib.load(MODEL_FILE)
        dc = list(clf.classes_).index(1)
    lm = make_lm()
    cap = cv2.VideoCapture(0)
    probs = collections.deque(maxlen=SMOOTH_WINDOW)
    dil = collections.deque(maxlen=PUPIL_WINDOW)
    con = collections.deque(maxlen=PUPIL_WINDOW)
    eyeh = collections.deque(maxlen=PERCLOS_FRAMES)
    calib = []
    base = None
    start = time.time()
    last_ts = -1
    dstreak = 0
    ystreak = 0
    found = {"drunk": False, "drowsy": False, "drug_cat": None}
    while time.time() - start < CAMERA_SEC:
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
        dt = "drunk: --"
        pt = "pupil: --"
        st = "alert: --"
        live = []
        if res.face_landmarks:
            lms = res.face_landmarks[0]
            pp = np.array([(p.x * w, p.y * h) for p in lms])
            if clf is not None:
                f = feats(lms)
                if f is not None:
                    pr = float(clf.predict_proba([f])[0][dc])
                    probs.append(pr)
                    avg = sum(probs) / len(probs)
                    dt = f"drunk prob {avg:.2f}"
                    dstreak = dstreak + 1 if avg >= DRUNK_THRESHOLD else 0
                    if dstreak >= SUSTAIN_FRAMES:
                        found["drunk"] = True
                        live.append("DRUNK")
            rs = [
                x
                for x in (
                    pupil_ratio(frame, pp, L_IRIS_C, L_IRIS_RING),
                    pupil_ratio(frame, pp, R_IRIS_C, R_IRIS_RING),
                )
                if x is not None
            ]
            if rs:
                r = float(np.mean(rs))
                if base is None:
                    calib.append(r)
                    pt = f"pupil calibrating {now-start:0.0f}/{PUPIL_CALIB_SEC:0.0f}s"
                    if now - start > PUPIL_CALIB_SEC and len(calib) > 10:
                        base = float(np.median(calib))
                else:
                    dd = r > base * PUPIL_DILATED
                    cc = r < base * PUPIL_CONSTRICTED
                    dil.append(dd)
                    con.append(cc)
                    pt = f"pupil {r:.2f} (base {base:.2f})"
                    if len(dil) >= PUPIL_WINDOW:
                        if sum(dil) / len(dil) > 0.6:
                            found["drug_cat"] = "dilated"
                            live.append("DRUG dilated")
                        elif sum(con) / len(con) > 0.6:
                            found["drug_cat"] = "constricted"
                            live.append("DRUG constricted")
                for ci in (L_IRIS_C, R_IRIS_C):
                    cv2.circle(frame, tuple(pp[ci].astype(int)), 3, (0, 255, 255), -1)
            e_avg = (ear(pp, L_EYE) + ear(pp, R_EYE)) / 2.0
            m_val = mar(pp, MOUTH)
            eyeh.append(1 if e_avg < EAR_CLOSED else 0)
            perclos = sum(eyeh) / len(eyeh) if eyeh else 0
            ystreak = ystreak + 1 if m_val > MAR_YAWN else 0
            st = f"eye {e_avg:.2f} perclos {perclos:.0%}"
            if len(eyeh) >= PERCLOS_FRAMES and perclos > PERCLOS_TRIGGER:
                found["drowsy"] = True
                live.append("DROWSY")
            if ystreak >= YAWN_FRAMES:
                found["drowsy"] = True
                live.append("DROWSY yawn")
        banner = "CHECKING..." if not live else "DETECTED: " + ", ".join(sorted(set(live)))
        color = (0, 140, 255) if not live else (0, 0, 255)
        if live:
            voice.say("Impairment detected.", 6)
        cv2.rectangle(frame, (0, 0), (w, 50), color, -1)
        cv2.putText(frame, banner, (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for i, t in enumerate([dt, pt, st]):
            yy = 90 + i * 26
            cv2.putText(frame, t, (15, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(frame, t, (15, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(
            frame,
            f"{CAMERA_SEC-(now-start):0.0f}s (ESC skip)",
            (15, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
        )
        cv2.imshow("DriveGuard - Camera Check", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyWindow("DriveGuard - Camera Check")
    return found


# ---------- shared game helpers ----------
click_pos = {"p": None}


def on_mouse(e, x, y, f, p):
    """Remember where the player clicked."""
    if e == cv2.EVENT_LBUTTONDOWN:
        click_pos["p"] = (x, y)


# ---- reaction game (DRUNK) ----
def game_reaction():
    """Reaction test, used after an alcohol flag: tap five green circles quickly."""
    W2, H2 = 640, 560
    TR = 55
    win = "DriveGuard - Reaction (drunk check)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    frame = np.zeros((H2, W2, 3), np.uint8)

    def d(target=None, msg="", sub=""):
        frame[:] = (28, 28, 28)
        if target:
            cv2.circle(frame, target, TR, (0, 200, 0), -1)
            cv2.circle(frame, target, TR, (255, 255, 255), 3)
            cv2.putText(
                frame,
                "TAP!",
                (target[0] - 35, target[1] + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )
        if msg:
            cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if sub:
            cv2.putText(frame, sub, (20, H2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    def wait(sec, msg=""):
        end = time.time() + sec
        while time.time() < end:
            d(msg=msg)
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                return False
        return True

    wait(2.2, "Reaction test: tap each green circle FAST")
    hits = 0
    times = []
    for rnd in range(1, 6):
        if not wait(random.uniform(0.6, 1.8), f"Round {rnd}: wait..."):
            cv2.destroyWindow(win)
            return None
        cx = random.randint(TR + 20, W2 - TR - 20)
        cy = random.randint(TR + 70, H2 - TR - 40)
        click_pos["p"] = None
        t0 = time.time()
        got = False
        while time.time() - t0 < 2.0:
            d(target=(cx, cy), msg=f"Round {rnd}: TAP")
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                cv2.destroyWindow(win)
                return None
            pt = click_pos["p"]
            if pt is not None and (pt[0] - cx) ** 2 + (pt[1] - cy) ** 2 <= TR**2:
                times.append(time.time() - t0)
                hits += 1
                got = True
                break
            click_pos["p"] = None
        wait(0.4, "Hit!" if got else "Missed")
    avg = sum(times) / len(times) if times else 999
    ok = hits >= 4 and avg <= 1.0
    level = "none / mild" if ok else ("moderate" if hits >= 3 else "severe")
    wait(3.0, f"{'PASS' if ok else 'FAIL'} - {hits}/5 hits, avg {avg:.2f}s, {level}")
    cv2.destroyWindow(win)
    return ok, level, f"{hits}/5 hits, avg {avg:.2f}s"


# ---- memory game (OPIOID / constricted) ----
def game_memory():
    """Memory test, used when pupils are constricted: repeat a pattern of squares."""
    W2, H2 = 640, 720
    GRID = 4
    CELL = 140
    MX = (W2 - GRID * CELL) // 2
    MY = 110
    win = "DriveGuard - Memory (opioid check)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    frame = np.zeros((H2, W2, 3), np.uint8)

    def rect(i):
        r, c = divmod(i, GRID)
        x = MX + c * CELL
        y = MY + r * CELL
        return x + 6, y + 6, x + CELL - 6, y + CELL - 6

    def at(pt):
        if pt is None:
            return None
        for i in range(GRID * GRID):
            x0, y0, x1, y1 = rect(i)
            if x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                return i
        return None

    def d(lit=set(), sel=set(), msg="", sub=""):
        frame[:] = (28, 28, 28)
        for i in range(GRID * GRID):
            x0, y0, x1, y1 = rect(i)
            col = (0, 215, 255) if i in lit else ((0, 200, 0) if i in sel else (70, 70, 70))
            cv2.rectangle(frame, (x0, y0), (x1, y1), col, -1)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (160, 160, 160), 2)
        if msg:
            cv2.putText(frame, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        if sub:
            cv2.putText(frame, sub, (20, H2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    def wait(sec, lit=set(), sel=set(), msg="", sub=""):
        end = time.time() + sec
        while time.time() < end:
            d(lit, sel, msg, sub)
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                return False
        return True

    wait(2.4, msg="Opioid-type: memory test", sub="Remember the amber squares, tap them back.")
    passed = 0
    for rnd, n in enumerate([4, 5], 1):
        pat = set(random.sample(range(GRID * GRID), n))
        wait(0.6, msg=f"Round {rnd}: get ready...")
        wait(1.2, lit=pat, msg=f"Round {rnd}: memorize!")
        sel = set()
        click_pos["p"] = None
        s = time.time()
        while len(sel) < n:
            d(sel=sel, msg=f"Tap {n} squares ({len(sel)}/{n})", sub=f"Time: {max(0,7-(time.time()-s)):.0f}s")
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                cv2.destroyWindow(win)
                return None
            if time.time() - s > 7:
                break
            c = at(click_pos["p"])
            if c is not None and c not in sel:
                sel.add(c)
                click_pos["p"] = None
        if sel == pat:
            passed += 1
        wait(1.4, lit=pat, sel=sel, msg=("Correct!" if sel == pat else "Wrong"), sub="Amber = actual")
    ok = passed >= 2
    level = "none / mild" if ok else ("moderate" if passed >= 1 else "severe")
    wait(3.0, msg=f"{'PASS' if ok else 'FAIL'} - {passed}/2 rounds, {level}")
    cv2.destroyWindow(win)
    return ok, level, f"{passed}/2 rounds"


# ---- sequence game (STIMULANT / dilated) ----
def game_sequence():
    """Number test, used when pupils are dilated: type back a sequence of digits."""
    W2, H2 = 560, 680
    win = "DriveGuard - Number memory (stimulant check)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    frame = np.zeros((H2, W2, 3), np.uint8)
    KEYS = {}
    labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "", "0", ""]
    bw, bh = 150, 110
    mx = (W2 - 3 * bw) // 2
    my = 230
    for idx, lab in enumerate(labels):
        if lab == "":
            continue
        r, c = divmod(idx, 3)
        x = mx + c * bw
        y = my + r * bh
        KEYS[lab] = (x + 6, y + 6, x + bw - 6, y + bh - 6)

    def at(pt):
        if pt is None:
            return None
        for lab, (x0, y0, x1, y1) in KEYS.items():
            if x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
                return lab
        return None

    def d(big="", keypad=False, entered="", msg="", sub=""):
        frame[:] = (28, 28, 28)
        if msg:
            cv2.putText(frame, msg, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if big:
            cv2.putText(frame, big, (W2 // 2 - 40, 160), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 215, 255), 6)
        if keypad:
            for lab, (x0, y0, x1, y1) in KEYS.items():
                cv2.rectangle(frame, (x0, y0), (x1, y1), (70, 70, 70), -1)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (160, 160, 160), 2)
                cv2.putText(frame, lab, (x0 + 55, y0 + 72), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            cv2.putText(
                frame, "Entered: " + entered, (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2
            )
        if sub:
            cv2.putText(frame, sub, (20, H2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    def wait(sec, **kw):
        end = time.time() + sec
        while time.time() < end:
            d(**kw)
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                return False
        return True

    wait(2.4, msg="Stimulant-type: number memory", sub="Watch the number, type it back in order.")
    passed = 0
    for rnd, n in enumerate([4, 5], 1):
        seq = [str(random.randint(0, 9)) for _ in range(n)]
        wait(0.7, msg=f"Round {rnd}: watch...")
        for dig in seq:
            if not wait(0.8, big=dig, msg=f"Round {rnd}: watch..."):
                cv2.destroyWindow(win)
                return None
            wait(0.2, msg=f"Round {rnd}: watch...")
        entered = ""
        click_pos["p"] = None
        s = time.time()
        while len(entered) < n:
            d(
                keypad=True,
                entered=entered,
                msg=f"Type the {n} digits",
                sub=f"Time: {max(0,9-(time.time()-s)):.0f}s",
            )
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                cv2.destroyWindow(win)
                return None
            if time.time() - s > 9:
                break
            k = at(click_pos["p"])
            if k is not None:
                entered += k
                click_pos["p"] = None
                wait(0.12, keypad=True, entered=entered)
        if entered == "".join(seq):
            passed += 1
        wait(
            1.5,
            msg=("Correct!" if entered == "".join(seq) else "Wrong"),
            sub=f"You: {entered} / {''.join(seq)}",
        )
    ok = passed >= 2
    level = "none / mild" if ok else ("moderate" if passed >= 1 else "severe")
    wait(3.0, msg=f"{'PASS' if ok else 'FAIL'} - {passed}/2 rounds, {level}")
    cv2.destroyWindow(win)
    return ok, level, f"{passed}/2 rounds"


def final_screen(lines, color):
    """Show the final result on a coloured screen."""
    f = np.zeros((560, 840, 3), np.uint8)
    f[:] = color
    for i, ln in enumerate(lines):
        cv2.putText(f, ln, (30, 70 + i * 46), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.imshow("DriveGuard - Result", f)
    cv2.waitKey(9000)
    cv2.destroyAllWindows()


def main():
    """Run the whole check from start to finish."""
    voice = Voice()
    print("Step 1: camera check (sit still to calibrate)...")
    f = camera_check(voice)
    flags = []
    if f["drunk"]:
        flags.append("DRUNK")
    if f["drowsy"]:
        flags.append("DROWSY")
    if f["drug_cat"]:
        flags.append("DRUG: " + CATS[f["drug_cat"]]["label"])
    print("Camera:", flags or ["clear"])
    # clean -> nothing
    if not flags:
        print("All clear - no game needed.")
        final_screen(["DriveGuard result:", "Camera: clear", "OK TO DRIVE"], (0, 100, 0))
        voice.say("All clear. You may drive.", 0)
        print("RESULT: OK TO DRIVE")
        return
    # pick ONE game by priority: drunk -> drug
    game = None
    header = ""
    if f["drunk"]:
        game = game_reaction
        header = "reaction"
    elif f["drug_cat"] == "constricted":
        game = game_memory
        header = "memory"
    elif f["drug_cat"] == "dilated":
        game = game_sequence
        header = "sequence"
    lines = ["DriveGuard result:", "Camera: " + ", ".join(flags)]
    if f["drug_cat"]:
        lines.append("Possible: " + ", ".join(CATS[f["drug_cat"]]["possible"]))
    if game is None:
        # drowsy-only: flagged but no game -> not fit
        lines.append("Drowsiness detected")
        lines.append("NOT FIT TO DRIVE")
        voice.say("You appear drowsy. Not fit to drive.", 0)
        final_screen(lines, (0, 0, 120))
        print("RESULT: NOT FIT TO DRIVE (drowsy)")
        return
    print(f"Step 2: {header} game...")
    g = game()
    if g is None:
        print("Game cancelled.")
        return
    ok, level, detail = g
    print(f"Game ({header}): {detail} -> impairment {level}")
    lines.append(f"Game ({header}): {level}  [{detail}]")
    lines.append("NOT FIT TO DRIVE")  # camera already flagged -> not fit regardless
    voice.say("You are not fit to drive.", 0)
    final_screen(lines, (0, 0, 120))
    print("RESULT: NOT FIT TO DRIVE")


if __name__ == "__main__":
    main()
