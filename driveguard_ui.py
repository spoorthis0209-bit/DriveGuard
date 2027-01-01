"""DriveGuard UI - welcome screen (name + email) -> runs the full check -> logs to CSV."""

import tkinter as tk
from tkinter import messagebox
import re, csv, os, datetime
import driveguard_full as dg

CSV_FILE = "results.csv"


def valid_email(e):
    """Basic check that the text looks like an email address."""
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", e.strip()))


def log_row(name, email, detected, verdict, game_detail):
    """Save one result to results.csv on this computer."""
    new = not os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "name", "email", "detected", "verdict", "game"])
        w.writerow(
            [
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                name.strip(),
                email.strip().lower(),
                detected,
                verdict,
                game_detail,
            ]
        )


def run_check(name, email, root):
    """Run the camera check and the matching game, then show and save the result."""
    root.withdraw()  # hide the welcome window while the check runs
    voice = dg.Voice()
    found = dg.camera_check(voice)
    flags = []
    if found["drunk"]:
        flags.append("DRUNK")
    if found["drowsy"]:
        flags.append("DROWSY")
    if found["drug_cat"]:
        flags.append("DRUG: " + dg.CATS[found["drug_cat"]]["label"])
    detected = ", ".join(flags) if flags else "clear"

    verdict = "OK TO DRIVE"
    game_detail = "-"
    if not flags:
        voice.say("All clear. You may drive.", 0)
        dg.final_screen(["DriveGuard result:", f"{name}", "Camera: clear", "OK TO DRIVE"], (0, 100, 0))
    else:
        game = None
        header = ""
        if found["drunk"]:
            game, header = dg.game_reaction, "reaction"
        elif found["drug_cat"] == "constricted":
            game, header = dg.game_memory, "memory"
        elif found["drug_cat"] == "dilated":
            game, header = dg.game_sequence, "sequence"
        verdict = "NOT FIT TO DRIVE"
        lines = ["DriveGuard result:", f"{name}", "Camera: " + detected]
        if found["drug_cat"]:
            lines.append("Possible: " + ", ".join(dg.CATS[found["drug_cat"]]["possible"]))
        if game is None:  # drowsy only
            game_detail = "drowsy (no game)"
            lines.append("Drowsiness detected")
            lines.append(verdict)
            voice.say("You appear drowsy. Not fit to drive.", 0)
            dg.final_screen(lines, (0, 0, 120))
        else:
            res = game()
            if res is None:
                game_detail = "game cancelled"
                lines.append("Check cancelled")
                dg.final_screen(lines, (80, 80, 80))
                verdict = "INCOMPLETE"
            else:
                ok, level, detail = res
                game_detail = f"{header} {level} [{detail}]"
                lines.append(f"Game ({header}): {level}  [{detail}]")
                lines.append(verdict)
                voice.say("You are not fit to drive.", 0)
                dg.final_screen(lines, (0, 0, 120))

    log_row(name, email, detected, verdict, game_detail)
    messagebox.showinfo(
        "DriveGuard", f"Result for {name}:\n\n{verdict}\n\nDetected: {detected}\nSaved to {CSV_FILE}"
    )
    # reset for next person
    root.deiconify()


def build_ui():
    root = tk.Tk()
    root.title("DriveGuard")
    root.geometry("460x420")
    root.configure(bg="#111111")
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.focus_force()

    tk.Label(root, text="DriveGuard", font=("Helvetica", 30, "bold"), fg="#00c3ff", bg="#111111").pack(
        pady=(34, 4)
    )
    tk.Label(root, text="Driver Fitness Check", font=("Helvetica", 13), fg="#bbbbbb", bg="#111111").pack(
        pady=(0, 26)
    )

    tk.Label(root, text="Name", font=("Helvetica", 12), fg="#ffffff", bg="#111111").pack(anchor="w", padx=50)
    name_e = tk.Entry(root, font=("Helvetica", 13), width=28)
    name_e.pack(pady=(2, 14))

    tk.Label(root, text="Email", font=("Helvetica", 12), fg="#ffffff", bg="#111111").pack(anchor="w", padx=50)
    email_e = tk.Entry(root, font=("Helvetica", 13), width=28)
    email_e.pack(pady=(2, 24))

    def on_start():
        name = name_e.get().strip()
        email = email_e.get().strip()
        if not name:
            messagebox.showwarning("DriveGuard", "Please enter your name.")
            return
        if not valid_email(email):
            messagebox.showwarning("DriveGuard", "Please enter a valid email.")
            return
        run_check(name, email, root)
        name_e.delete(0, tk.END)
        email_e.delete(0, tk.END)

    tk.Button(
        root,
        text="Start Check",
        font=("Helvetica", 15, "bold"),
        bg="#00c3ff",
        fg="#000000",
        width=16,
        height=1,
        command=on_start,
    ).pack(pady=6)
    tk.Label(
        root,
        text="Sit still for 3s to calibrate. ESC closes a check window.",
        font=("Helvetica", 9),
        fg="#888888",
        bg="#111111",
    ).pack(pady=(18, 0))

    root.mainloop()


if __name__ == "__main__":
    build_ui()
