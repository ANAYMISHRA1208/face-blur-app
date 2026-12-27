"""Local regression tests using generated video frames."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import tracker
from utils import FaceEngine, apply_blur, expand_box


class FakeEngine:
    def __init__(self, recognition=False, **kwargs):
        self.recognition = recognition

    def detect(self, frame):
        return [SimpleNamespace(box=(10, 10, 40, 40)), SimpleNamespace(box=(90, 10, 40, 40))]

    def feature(self, frame, detection):
        return np.array([1, 0] if detection.box[0] < 50 else [0, 1], dtype=np.float32)


class ProcessingTests(unittest.TestCase):
    def test_database_matches_and_separates(self):
        db = tracker.FaceDatabase(0.45)
        a = np.array([1, 0], dtype=np.float32)
        b = np.array([0, 1], dtype=np.float32)
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertEqual(db.add_or_update(a, image), 1)
        self.assertEqual(db.add_or_update(b, image), 2)
        self.assertEqual(db.match(a), 1)
        self.assertEqual(db.match(b), 2)
        self.assertIsNone(db.match(np.array([-1, 0], dtype=np.float32)))

    def test_blur_bounds_and_pixelation(self):
        frame = np.random.default_rng(42).integers(0, 256, (60, 80, 3), dtype=np.uint8)
        before = frame.copy()
        box = expand_box((0, 0, 20, 20), frame.shape)
        self.assertEqual(box[:2], (0, 0))
        apply_blur(frame, box, pixelate=True)
        self.assertFalse(np.array_equal(frame[:20, :20], before[:20, :20]))
        np.testing.assert_array_equal(frame[:, 30:], before[:, 30:])

    def test_selective_blurs_only_selected_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            output = Path(folder) / "output.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 64))
            self.assertTrue(writer.isOpened())
            frame = np.random.default_rng(11).integers(0, 256, (64, 160, 3), dtype=np.uint8)
            for _ in range(4):
                writer.write(frame)
            writer.release()
            with patch.object(tracker, "FaceEngine", FakeEngine):
                db = tracker.extract_unique_faces(source, sample_every_n_frames=1)
                self.assertEqual(len(db.faces), 2)
                tracker.process_video_selective(source, output, db, [1], use_pixelate=True)
            cap = cv2.VideoCapture(str(output))
            ok, result = cap.read()
            cap.release()
            self.assertTrue(ok)
            # Blurred region loses detail while the other remains textured.
            self.assertLess(float(result[12:48, 12:48].std()), float(result[12:48, 92:128].std()))

    def test_real_models_load(self):
        engine = FaceEngine(recognition=True)
        self.assertEqual(engine.detect(np.zeros((320, 320, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
