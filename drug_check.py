"""DriveGuard - drug-category screening (pupil) + impairment game."""

import os, time, collections, urllib.request, random
import numpy as np, cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
PUPIL_CALIB_SEC = 3.0
PUPIL_DILATED = 1.40
PUPIL_CONSTRICTED = 0.60
PUPIL_WINDOW = 20
CAMERA_SEC = 12.0
BRIGHTEN_TARGET = 90
L_IRIS_C, R_IRIS_C = 468, 473
L_IRIS_RING, R_IRIS_RING = [469, 470, 471, 472], [474, 475, 476, 477]

CATEGORIES = {
    "dilated": {
        "label": "Stimulant-type (pupils DILATED)",
        "possible": ["methamphetamine", "cocaine", "MDMA/ecstasy", "LSD"],
    },
    "constricted": {
        "label": "Opioid-type (pupils CONSTRICTED)",
        "possible": ["heroin", "morphine", "fentanyl", "codeine"],
    },
}

# ---- game settings ----
W, H = 640, 720
GRID = 4
CELL = 140
MARGIN_X = (W - GRID * CELL) // 2
MARGIN_Y = 110
LIT_COUNT = [4, 5]
SHOW_SEC = 1.2
ANSWER_LIMIT = 7.0


def ensure_model():
    """Download the MediaPipe face model the first time the program runs."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


def make_landmarker():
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


def brighten(img):
    """Lighten dark frames so the face can still be found at night."""
    m = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    return (
        img
        if m >= BRIGHTEN_TARGET
        else cv2.convertScaleAbs(img, alpha=min(BRIGHTEN_TARGET / (m + 1e-6), 3.0), beta=15)
    )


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


def camera_check():
    """Watch pupils; return 'dilated'/'constricted'/'normal'/'no-read'."""
    ensure_model()
    lm = make_landmarker()
    cap = cv2.VideoCapture(0)
    calib = []
    base = None
    hist = collections.deque(maxlen=PUPIL_WINDOW)
    dil = collections.deque(maxlen=PUPIL_WINDOW)
    con = collections.deque(maxlen=PUPIL_WINDOW)
    start = time.time()
    last_ts = -1
    result = "no-read"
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
        txt = "pupil: --"
        if res.face_landmarks:
            pp = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]])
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
                    txt = f"calibrating {now-start:0.0f}/{PUPIL_CALIB_SEC:0.0f}s - sit still"
                    if now - start > PUPIL_CALIB_SEC and len(calib) > 10:
                        base = float(np.median(calib))
                else:
                    d = r > base * PUPIL_DILATED
                    c = r < base * PUPIL_CONSTRICTED
                    dil.append(d)
                    con.append(c)
                    txt = f"pupil {r:.2f} (base {base:.2f})"
                    if len(dil) >= PUPIL_WINDOW:
                        if sum(dil) / len(dil) > 0.6:
                            result = "dilated"
                        elif sum(con) / len(con) > 0.6:
                            result = "constricted"
                        else:
                            result = "normal"
            for ci in (L_IRIS_C, R_IRIS_C):
                cv2.circle(frame, tuple(pp[ci].astype(int)), 3, (0, 255, 255), -1)
        cv2.rectangle(frame, (0, 0), (w, 50), (0, 140, 255), -1)
        cv2.putText(
            frame, "PUPIL CHECK - sit still", (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )
        cv2.putText(frame, txt, (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, txt, (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("DriveGuard - Pupil Check", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyWindow("DriveGuard - Pupil Check")
    return result


# ---- memory game ----
click_pos = {"p": None}


def on_mouse(e, x, y, f, p):
    """Remember where the player clicked."""
    if e == cv2.EVENT_LBUTTONDOWN:
        click_pos["p"] = (x, y)


def cell_rect(i):
    r, c = divmod(i, GRID)
    x = MARGIN_X + c * CELL
    y = MARGIN_Y + r * CELL
    return x + 6, y + 6, x + CELL - 6, y + CELL - 6


def cell_at(pt):
    if pt is None:
        return None
    for i in range(GRID * GRID):
        x0, y0, x1, y1 = cell_rect(i)
        if x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
            return i
    return None


def gdraw(frame, lit=set(), sel=set(), msg="", sub=""):
    frame[:] = (28, 28, 28)
    for i in range(GRID * GRID):
        x0, y0, x1, y1 = cell_rect(i)
        col = (0, 215, 255) if i in lit else ((0, 200, 0) if i in sel else (70, 70, 70))
        cv2.rectangle(frame, (x0, y0), (x1, y1), col, -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (160, 160, 160), 2)
    if msg:
        cv2.putText(frame, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if sub:
        cv2.putText(frame, sub, (20, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)


def gshow(win, frame, sec, lit=set(), sel=set(), msg="", sub=""):
    end = time.time() + sec
    while time.time() < end:
        gdraw(frame, lit, sel, msg, sub)
        cv2.imshow(win, frame)
        if cv2.waitKey(20) & 0xFF == 27:
            return False
    return True


def play_game(category_label):
    """Memory game that measures how strong the impairment seems."""
    win = "DriveGuard - Impairment Test"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    frame = np.zeros((H, W, 3), np.uint8)
    gshow(win, frame, 2.8, msg=category_label, sub="Memory test: remember the amber squares, tap them back.")
    passed = 0
    times = []
    for rnd, n in enumerate(LIT_COUNT, 1):
        pattern = set(random.sample(range(GRID * GRID), n))
        gshow(win, frame, 0.6, msg=f"Round {rnd}: get ready...")
        gshow(win, frame, SHOW_SEC, lit=pattern, msg=f"Round {rnd}: memorize!")
        sel = set()
        click_pos["p"] = None
        s = time.time()
        while len(sel) < n:
            left = max(0, ANSWER_LIMIT - (time.time() - s))
            gdraw(frame, sel=sel, msg=f"Tap the {n} squares ({len(sel)}/{n})", sub=f"Time: {left:.0f}s")
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                cv2.destroyWindow(win)
                return None
            if time.time() - s > ANSWER_LIMIT:
                break
            c = cell_at(click_pos["p"])
            if c is not None and c not in sel:
                sel.add(c)
                click_pos["p"] = None
        times.append(time.time() - s)
        if sel == pattern:
            passed += 1
        gshow(
            win,
            frame,
            1.4,
            lit=pattern,
            sel=sel,
            msg=("Correct!" if sel == pattern else "Wrong"),
            sub="Amber = actual pattern",
        )
    avg = sum(times) / len(times) if times else 999
    cv2.destroyWindow(win)
    return passed, len(LIT_COUNT), avg


def impairment_level(passed, total, avg):
    frac = passed / total if total else 0
    slow = avg > ANSWER_LIMIT * 0.7
    if frac >= 1.0 and not slow:
        return "none / mild"
    if frac >= 0.5:
        return "moderate"
    return "severe"


def final_screen(lines, color):
    f = np.zeros((520, 760, 3), np.uint8)
    f[:] = color
    for i, ln in enumerate(lines):
        cv2.putText(f, ln, (30, 70 + i * 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.imshow("DriveGuard - Result", f)
    cv2.waitKey(8000)
    cv2.destroyAllWindows()


def main():
    """Run the whole check from start to finish."""
    print("Step 1: pupil check (sit still for calibration)...")
    cat = camera_check()
    print("Pupil result:", cat)
    if cat in ("dilated", "constricted"):
        info = CATEGORIES[cat]
        print(info["label"])
        print("Possible substances:", ", ".join(info["possible"]))
        g = play_game(info["label"])
        if g is None:
            print("Game cancelled.")
            return
        passed, total, avg = g
        level = impairment_level(passed, total, avg)
        print(f"Game: {passed}/{total} rounds, avg {avg:.1f}s -> impairment: {level}")
        lines = [
            info["label"],
            "Possible: " + ", ".join(info["possible"]),
            f"Impairment level: {level}",
            f"(game: {passed}/{total} rounds, avg {avg:.1f}s)",
            "NOT FIT TO DRIVE" if level != "none / mild" else "Borderline - recheck",
        ]
        final_screen(lines, (0, 0, 120) if level != "none / mild" else (0, 90, 120))
    elif cat == "normal":
        print("Pupils normal - no drug-category signal.")
        final_screen(["Pupils normal", "No drug-category signal detected", "OK"], (0, 100, 0))
    else:
        print("Could not read pupils (lighting/eyes). Try better light, no glasses.")
        final_screen(["Could not read pupils", "Try brighter light, remove glasses"], (80, 80, 80))


if __name__ == "__main__":
    main()
