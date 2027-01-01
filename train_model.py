"""Train the alcohol classifier from photos, step by step.

Put photos in two folders, then run:  python train_model.py --data data

    data/sober/   photos of sober faces
    data/drunk/   photos of drunk faces

Steps: find the face in each photo, turn it into 956 numbers, compare four
classifiers with cross-validation, test the best one on unseen photos, save it.

This script follows the method of the original Google Colab training. It is a clean
rewrite, not the original notebook, and the photos are not included.
"""

import argparse
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from driveguard_full import MODEL_PATH, brighten, ensure_model, feats

CLASSES = ("sober", "drunk")  # the position is the label: sober = 0, drunk = 1
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_photos(folder):
    """Return (features, labels) for every photo in which a face is found."""
    ensure_model()
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
    )
    features, labels = [], []
    with vision.FaceLandmarker.create_from_options(options) as finder:
        for label, name in enumerate(CLASSES):
            photos = sorted(p for p in (Path(folder) / name).glob("*") if p.suffix.lower() in PHOTO_TYPES)
            used = 0
            for path in photos:
                image = cv2.imread(str(path))
                if image is None:
                    continue
                # Use the same brightening and features as the live camera check.
                rgb = cv2.cvtColor(brighten(image), cv2.COLOR_BGR2RGB)
                found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
                row = feats(found[0]) if found else None
                if row is not None:
                    features.append(row)
                    labels.append(label)
                    used += 1
            print(f"{name}: a face was found in {used} of {len(photos)} photos")
    return np.array(features), np.array(labels, dtype=int)


def candidates():
    """The classifiers to compare. Scaling is part of each pipeline, so test photos never influence it."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0),
        "SVM": make_pipeline(
            StandardScaler(), SVC(class_weight="balanced", probability=True, random_state=0)
        ),
        "Nearest Neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    }


def train(features, labels):
    """Choose the best classifier on 80% of the photos, then test it once on the other 20%."""
    smallest = np.bincount(labels, minlength=2).min()
    if smallest < 10:
        raise ValueError(f"need at least 10 usable photos in each folder, found {smallest}")
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=0
    )
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    results = {}
    for name, model in candidates().items():
        results[name] = cross_val_score(model, x_train, y_train, cv=folds, scoring="balanced_accuracy").mean()
        print(f"{name:20} {results[name]:.1%}")
    best = max(results, key=results.get)
    model = candidates()[best].fit(x_train, y_train)
    predicted = model.predict(x_test)
    print(f"\nBest: {best}. Results on {len(y_test)} unseen photos:")
    print(classification_report(y_test, predicted, target_names=CLASSES, zero_division=0))
    print("Confusion matrix (rows = truth, columns = prediction):")
    print(confusion_matrix(y_test, predicted))
    return best, model


def main():
    parser = argparse.ArgumentParser(description="Train the alcohol classifier from photos.")
    parser.add_argument("--data", default="data", help="folder that contains sober/ and drunk/")
    parser.add_argument("--out", default="new_model.joblib", help="where to save the model")
    args = parser.parse_args()
    try:
        _, model = train(*load_photos(args.data))
    except ValueError as problem:
        parser.error(str(problem))
    joblib.dump(model, args.out)
    print(f"\nSaved {args.out}. To use it, rename it to drunk_model.joblib.")


if __name__ == "__main__":
    main()
