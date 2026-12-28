"""Regression tests for pose changes and duplicate entries."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from tracker import FaceDatabase, FaceTracker


def feature(degrees):
    angle = math.radians(degrees)
    return np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)


class TrackingTests(unittest.TestCase):
    def test_angle_change_keeps_identity(self):
        db = FaceDatabase(0.75)
        tracker = FaceTracker(db)
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        for index, angle in enumerate(range(0, 181, 45)):
            detection = SimpleNamespace(box=(10 + index, 10, 40, 40))
            ids = tracker.assign([detection], [feature(angle)], index, [image], create=True)
            self.assertEqual(ids, [1])
        self.assertEqual(len(db.faces), 1)

    def test_simultaneous_faces_get_different_ids(self):
        db = FaceDatabase(0.30)
        tracker = FaceTracker(db)
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        detections = [SimpleNamespace(box=(10, 10, 40, 40)), SimpleNamespace(box=(90, 10, 40, 40))]
        ids = tracker.assign(detections, [feature(0), feature(5)], 0, [image, image], create=True)
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(len(db.faces), 2)

    def test_scene_cut_clears_motion_tracks(self):
        tracker = FaceTracker(FaceDatabase())
        tracker.observe_scene(np.zeros((120, 120, 3), dtype=np.uint8))
        tracker.tracks[1] = object()
        tracker.observe_scene(np.full((120, 120, 3), 255, dtype=np.uint8))
        self.assertEqual(tracker.tracks, {})

    def test_manual_merge_keeps_samples_and_stable_ids(self):
        db = FaceDatabase()
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        first = db.add_or_update(feature(0), image)
        second = db.add_or_update(feature(90), image)
        self.assertEqual(db.merge_faces([first, second]), first)
        self.assertEqual(len(db.faces), 1)
        self.assertEqual(db.match(feature(90)), first)
        third = db.add_or_update(feature(180), image)
        self.assertGreater(third, second)


if __name__ == "__main__":
    unittest.main()
