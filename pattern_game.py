"""DriveGuard - Memory Pattern Game (HARD: 4x4 grid, 2 rounds, both must pass)."""

import cv2, numpy as np, time, random

W, H = 640, 720
GRID = 4
CELL = 140
MARGIN_X = (W - GRID * CELL) // 2
MARGIN_Y = 110
LIT_COUNT = [4, 5]  # 2 rounds: 4 squares, then 5
SHOW_SEC = 1.2  # shorter viewing = harder
ANSWER_LIMIT = 7.0
PASS_ROUNDS = 2  # must get BOTH right


def cell_rect(i):
    """Return the corners of one square in the grid."""
    r, c = divmod(i, GRID)
    x = MARGIN_X + c * CELL
    y = MARGIN_Y + r * CELL
    return x + 6, y + 6, x + CELL - 6, y + CELL - 6


click_pos = {"p": None}


def on_mouse(e, x, y, flags, param):
    """Remember where the player clicked."""
    if e == cv2.EVENT_LBUTTONDOWN:
        click_pos["p"] = (x, y)


def cell_at(pt):
    """Return the square under a click, if any."""
    if pt is None:
        return None
    for i in range(GRID * GRID):
        x0, y0, x1, y1 = cell_rect(i)
        if x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
            return i
    return None


def draw(frame, lit=set(), selected=set(), msg="", sub=""):
    """Draw the grid."""
    frame[:] = (28, 28, 28)
    for i in range(GRID * GRID):
        x0, y0, x1, y1 = cell_rect(i)
        col = (0, 215, 255) if i in lit else ((0, 200, 0) if i in selected else (70, 70, 70))
        cv2.rectangle(frame, (x0, y0), (x1, y1), col, -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (160, 160, 160), 2)
    if msg:
        cv2.putText(frame, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if sub:
        cv2.putText(frame, sub, (20, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)


def show_for(win, frame, sec, lit=set(), selected=set(), msg="", sub=""):
    """Keep a screen visible for some seconds."""
    end = time.time() + sec
    while time.time() < end:
        draw(frame, lit, selected, msg, sub)
        cv2.imshow(win, frame)
        if cv2.waitKey(20) & 0xFF == 27:
            return False
    return True


def play():
    """Play two rounds. Both must be right to pass."""
    win = "DriveGuard - Memory Pattern"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    frame = np.zeros((H, W, 3), np.uint8)
    show_for(
        win,
        frame,
        2.5,
        msg="Impairment detected - memory test",
        sub="Memorize the amber pattern (shows briefly!), then tap it back. ESC quits.",
    )
    rounds_passed = 0
    times = []
    for rnd, n in enumerate(LIT_COUNT, 1):
        pattern = set(random.sample(range(GRID * GRID), n))
        show_for(win, frame, 0.6, msg=f"Round {rnd}: get ready...")
        show_for(win, frame, SHOW_SEC, lit=pattern, msg=f"Round {rnd}: memorize FAST!")
        selected = set()
        click_pos["p"] = None
        start = time.time()
        while len(selected) < n:
            left = max(0, ANSWER_LIMIT - (time.time() - start))
            draw(
                frame,
                selected=selected,
                msg=f"Tap the {n} squares ({len(selected)}/{n})",
                sub=f"Time: {left:.0f}s",
            )
            cv2.imshow(win, frame)
            if cv2.waitKey(20) & 0xFF == 27:
                cv2.destroyWindow(win)
                return None
            if time.time() - start > ANSWER_LIMIT:
                break
            c = cell_at(click_pos["p"])
            if c is not None and c not in selected:
                selected.add(c)
                click_pos["p"] = None
        times.append(time.time() - start)
        correct = selected == pattern
        if correct:
            rounds_passed += 1
        show_for(
            win,
            frame,
            1.6,
            lit=pattern,
            selected=selected,
            msg=("Correct!" if correct else "Wrong"),
            sub="Amber = actual pattern",
        )
    avg = sum(times) / len(times) if times else 999
    passed = rounds_passed >= PASS_ROUNDS
    show_for(
        win,
        frame,
        3.5,
        msg=("PASS - you may drive" if passed else "FAIL - not fit to drive"),
        sub=f"{rounds_passed}/{len(LIT_COUNT)} rounds, avg {avg:.1f}s",
    )
    cv2.destroyWindow(win)
    return passed, rounds_passed, avg


if __name__ == "__main__":
    print("RESULT:", play())
