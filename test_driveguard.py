"""Tests for the parts that do not need a camera. Run: python -m unittest test_driveguard -v"""

import unittest
from types import SimpleNamespace

import cv2
import joblib
import numpy as np

import app
import driveguard_full as dg
import train_model


def face(scale=1.0, shift=0.0):
    """Made-up landmarks: 478 fixed random points, optionally moved and resized."""
    points = np.random.default_rng(0).random((478, 2)) * scale + shift
    return [SimpleNamespace(x=x, y=y) for x, y in points]


class Features(unittest.TestCase):
    def test_position_and_distance_do_not_matter(self):
        np.testing.assert_allclose(dg.feats(face()), dg.feats(face(scale=0.5, shift=0.2)), atol=1e-9)

    def test_closed_eye_has_lower_ratio(self):
        def eye(height):
            return np.array([(0, 0), (1, height), (2, height), (3, 0), (2, -height), (1, -height)], float)

        self.assertLess(dg.ear(eye(0.1), range(6)), dg.ear(eye(1.0), range(6)))

    def test_larger_pupil_gives_larger_ratio(self):
        def measure(pupil):
            image = np.full((200, 200, 3), 255, np.uint8)
            cv2.circle(image, (100, 100), 40, (150, 150, 150), -1)
            cv2.circle(image, (100, 100), pupil, (0, 0, 0), -1)
            points = np.array([(100, 100), (140, 100), (100, 140), (60, 100), (100, 60)], float)
            return dg.pupil_ratio(image, points, 0, [1, 2, 3, 4])

        self.assertAlmostEqual(measure(12), 12 / 40, delta=0.07)
        self.assertLess(measure(12), measure(24))


class Model(unittest.TestCase):
    def test_model_matches_features(self):
        model = joblib.load(dg.MODEL_FILE)
        features = dg.feats(face())
        self.assertEqual(model.n_features_in_, len(features))
        self.assertAlmostEqual(model.predict_proba([features])[0].sum(), 1.0)


class Training(unittest.TestCase):
    def test_learns_a_clear_difference(self):
        rng = np.random.default_rng(0)
        labels = np.repeat([0, 1], 40)
        features = rng.normal(size=(80, 956)) + labels[:, None] * 1.5
        _, model = train_model.train(features, labels)
        self.assertGreater(model.score(features, labels), 0.9)
        self.assertEqual(list(model.classes_), [0, 1])

    def test_too_few_photos_is_refused(self):
        with self.assertRaises(ValueError):
            train_model.train(np.zeros((6, 956)), np.array([0, 0, 0, 1, 1, 1]))


class WebApp(unittest.TestCase):
    def test_form_opens_and_rejects_bad_email(self):
        client = app.app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        reply = client.post("/start", data={"name": "Test", "email": "not-an-email"})
        self.assertIn(b"valid email", reply.data)


if __name__ == "__main__":
    unittest.main()
