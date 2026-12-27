"""Regression coverage for intermittent missed face detections."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import tracker
from temporal_masks import MaskPlan


class IntermittentEngine:
    def __init__(self, **kwargs):
        self.index = 0

    def detect(self, frame):
        self.index += 1
        return [SimpleNamespace(box=(20, 15, 40, 40))] if self.index % 2 == 0 else []

    def feature(self, frame, detection):
        return np.array([1, 0], dtype=np.float32)


class TemporalMaskTests(unittest.TestCase):
    def test_uncertain_matches_are_covered_when_enabled(self):
        db = tracker.FaceDatabase()
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        db.add_or_update(np.array([1, 0], dtype=np.float32), image)
        db.add_or_update(np.array([0, 1], dtype=np.float32), image)
        self.assertTrue(tracker.should_blur_face(db, None, np.array([0.7, 0.7]), {1}, True))
        self.assertFalse(tracker.should_blur_face(db, 2, np.array([0, 1]), {1}, True))
        self.assertTrue(tracker.should_blur_face(db, 2, np.array([0.7, 0.7]), {1}, True))
        self.assertFalse(tracker.should_blur_face(db, None, np.array([0.7, 0.7]), {1}, False))

    def test_interpolates_and_pads_without_crossing_cut(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        plan = MaskPlan(10)
        for index in range(12):
            image = frame if index < 8 else np.full_like(frame, 255)
            observations = [((10 + index, 10, 20, 20), 1)] if index in (2, 5) else []
            plan.add_frame(index, image, observations)
        plan.finish(12)
        masks = [plan.boxes_at(i) for i in range(12)]
        self.assertTrue(all(masks[i] for i in range(8)))
        self.assertFalse(any(masks[i] for i in range(8, 12)))
        self.assertAlmostEqual(masks[3][0][0][0], 13)

    def test_video_blur_survives_missing_detections(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "source.mp4", Path(folder) / "output.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 80))
            self.assertTrue(writer.isOpened())
            frame = np.random.default_rng(4).integers(0, 256, (80, 100, 3), dtype=np.uint8)
            for _ in range(6):
                writer.write(frame)
            writer.release()
            db = tracker.FaceDatabase()
            db.add_or_update(np.array([1, 0], dtype=np.float32), frame[:20, :20])
            with patch.object(tracker, "FaceEngine", IntermittentEngine):
                tracker.process_video_selective(source, output, db, [1], use_pixelate=True)
                tracker.process_video_auto_blur(source, Path(folder) / "auto.mp4", use_pixelate=True)
            cap = cv2.VideoCapture(str(output))
            count = 0
            while True:
                ok, result = cap.read()
                if not ok:
                    break
                self.assertLess(float(result[20:50, 25:55].std()), float(result[20:50, 65:95].std()))
                count += 1
            cap.release()
            self.assertEqual(count, 6)
            cap = cv2.VideoCapture(str(Path(folder) / "auto.mp4"))
            count = 0
            while True:
                ok, result = cap.read()
                if not ok:
                    break
                self.assertLess(float(result[20:50, 25:55].std()), float(result[20:50, 65:95].std()))
                count += 1
            cap.release()
            self.assertEqual(count, 6)


if __name__ == "__main__":
    unittest.main()
