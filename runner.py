"""Runs one Drivora check, then writes the result to latest_result.json for the web page."""

import sys, csv, os, json, datetime
import driveguard_full as dg

CSV_FILE = "results.csv"
RESULT_FILE = "latest_result.json"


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


def write_result(d):
    """Save the latest result so the web page can show it."""
    with open(RESULT_FILE, "w") as f:
        json.dump(d, f)


def main():
    """Run one check for the name and email given on the command line."""
    name = sys.argv[1] if len(sys.argv) > 1 else "Guest"
    email = sys.argv[2] if len(sys.argv) > 2 else ""
    voice = dg.Voice()
    found = dg.camera_check(voice)
    flags = []
    if found["drunk"]:
        flags.append("Alcohol (drunk)")
    if found["drowsy"]:
        flags.append("Drowsiness")
    if found["drug_cat"]:
        flags.append("Drug: " + dg.CATS[found["drug_cat"]]["label"])
    detected = ", ".join(flags) if flags else "clear"
    verdict = "OK TO DRIVE"
    game_detail = "-"
    possible = ""
    level = "-"

    if flags:
        game = None
        header = ""
        if found["drunk"]:
            game, header = dg.game_reaction, "reaction"
        elif found["drug_cat"] == "constricted":
            game, header = dg.game_memory, "memory"
        elif found["drug_cat"] == "dilated":
            game, header = dg.game_sequence, "sequence"
        verdict = "NOT FIT TO DRIVE"
        if found["drug_cat"]:
            possible = ", ".join(dg.CATS[found["drug_cat"]]["possible"])
        if game is not None:
            res = game()
            if res is not None:
                ok, level, detail = res
                game_detail = f"{header}: {detail}"
        else:
            game_detail = "drowsiness (no game)"

    voice.say("You are not fit to drive." if verdict != "OK TO DRIVE" else "All clear. You may drive.", 0)
    log_row(name, email, detected, verdict, game_detail)
    write_result(
        {
            "name": name,
            "verdict": verdict,
            "detected": detected,
            "possible": possible,
            "game": game_detail,
            "level": level,
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    print("RESULT:", verdict)


if __name__ == "__main__":
    main()
