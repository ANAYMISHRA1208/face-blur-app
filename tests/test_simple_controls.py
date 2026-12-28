import unittest
from unittest.mock import patch

import cv2
import numpy as np

from face_core.search import FaceScan, Observation
from face_core.pipeline import FaceDatabase, should_blur_face
from face_core.media import apply_face_effect


class SimpleControlsTests(unittest.TestCase):
    def test_regroup_uses_cached_observations(self):
        ok, image = cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))
        self.assertTrue(ok)
        a = np.array([1., 0.], np.float32)
        b = np.array([0.6, 0.8], np.float32)
        scan = FaceScan(25, 0.65, [
            (0, 0, [Observation((0, 0, 20, 20), a, image.tobytes())]),
            (25, 0, [Observation((0, 0, 20, 20), b, image.tobytes())]),
        ])
        with patch("face_core.search.FaceEngine", side_effect=AssertionError("Unexpected rescan")):
            self.assertEqual(len(scan.group(0.5).faces), 1)
            self.assertEqual(len(scan.group(0.7).faces), 2)

    def test_keep_selected_blurs_uncertain_and_other_faces(self):
        db = FaceDatabase(0.45)
        a = np.array([1., 0.], np.float32)
        b = np.array([0., 1.], np.float32)
        first = db.add_or_update(a, np.zeros((2, 2, 3), np.uint8))
        second = db.add_or_update(b, np.zeros((2, 2, 3), np.uint8))
        self.assertFalse(should_blur_face(db, first, a, {first}, True, keep_selected=True))
        self.assertTrue(should_blur_face(db, second, b, {first}, True, keep_selected=True))
        self.assertTrue(should_blur_face(db, None, a, {first}, True, keep_selected=True))
        mixed = np.array([0.707, 0.707], np.float32)
        self.assertTrue(should_blur_face(db, first, mixed, {first}, True, keep_selected=True))

    def test_effect_covers_face_core_for_all_shapes(self):
        original = np.random.default_rng(7).integers(0, 256, (90, 90, 3), dtype=np.uint8)
        for style in ("Gaussian blur", "Pixelate"):
            for shape in ("Rounded", "Rectangle", "Oval"):
                frame = original.copy()
                apply_face_effect(frame, (25.5, 25.5, 40., 40.),
                                  dict(style=style, shape=shape, strength=90, padding=.25, feather=.5),
                                  temporal_margin=.4)
                self.assertFalse(np.array_equal(frame[25:65, 25:65], original[25:65, 25:65]))
                np.testing.assert_array_equal(frame[:5], original[:5])


if __name__ == "__main__":
    unittest.main()
