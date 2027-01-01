# DriveGuard (Drivora): Driver Impairment Check

A webcam looks at a driver's face for 12 seconds and checks for signs of alcohol, drugs or tiredness. If it finds any, a short game measures how strong the impairment seems.

**Try it now, no install:** [spoorthis0209-bit.github.io/drivora](https://spoorthis0209-bit.github.io/drivora/) (needs a webcam; video stays on your device). The browser version's code is in the [drivora repository](https://github.com/spoorthis0209-bit/drivora).

> This is a student research prototype. It is not a medical or legal test, and must not be used to decide whether someone can drive.

## How it works

```mermaid
flowchart LR
 A[Webcam] --> B[MediaPipe: 478 face points]
 B --> C[Alcohol: trained classifier]
 B --> D[Drugs: change in pupil size]
 B --> E[Tiredness: closed eyes, yawning]
 C --> F{Anything found?}
 D --> F
 E --> F
 F -->|No| G[OK to drive]
 F -->|Yes| H[Matching game, if any]
 H --> I[Not fit to drive]
```

| Check | Method | Game if found |
|---|---|---|
| Alcohol | Logistic Regression on the positions of 478 face points | Tap the circles quickly |
| Drugs, pupils smaller | Pupil size below 60% of the driver's starting size | Repeat a pattern |
| Drugs, pupils larger | Pupil size above 140% of the driver's starting size | Repeat a number |
| Tiredness | Eyes closed in most frames (EAR, PERCLOS) or a long yawn (MAR) | None |

Only the alcohol check is a trained model. The other two are measurements with fixed limits.

## Run it on your computer

You need a webcam and Python 3.9 to 3.12.

```bash
git clone https://github.com/spoorthis0209-bit/DriveGuard.git
cd DriveGuard
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000, enter a name and email, and start the check. The face model downloads once, on the first run. Results are saved only on your computer, in `results.csv`.

To run the tests, which need no camera: `python -m unittest test_driveguard -v`

## Train the alcohol model yourself

Put photos in `data/sober/` and `data/drunk/`, at least 10 usable faces in each, then run:

```bash
python train_model.py --data data
```

It finds the face in each photo, compares four classifiers, tests the best one on photos it has not seen, and saves the model. The script is a clean rewrite of the original Google Colab training method.

## Read the code

Start with `driveguard_full.py`. It holds the whole process in order: features, camera check, games, verdict.

| File | What it does |
|---|---|
| `driveguard_full.py` | The full check |
| `app.py`, `runner.py` | Web page that starts a check and shows the result |
| `driveguard.py` | Non-stop monitoring with voice warnings |
| `driveguard_ui.py` | Desktop window instead of the web page |
| `drug_check.py` | Pupil check on its own |
| `interlock.py` | Idea for a car lock: start only if the check and a game are passed |
| `pattern_game.py` | Memory game on its own |
| `test_driveguard.py` | Tests |
| `train_model.py` | Trains the alcohol classifier from photos |
| `drunk_model.joblib` | The trained alcohol classifier |
| `drunk_model_BIASED_BACKUP.joblib` | An earlier, biased model, not used |

## Limits

- The training photos are not included, so the original accuracy cannot be repeated from this repository alone.
- If the sober and drunk photos come from different sources, a model can learn the difference between the sources instead of signs of alcohol.
- Lighting, glasses, camera quality and individual faces can change the result.
- Pupils also react to light, so the drug check can be wrong.

## Built with

Python, MediaPipe, OpenCV, scikit-learn, Flask, pyttsx3

**Author:** Spoorthi Srinivas Murthy
