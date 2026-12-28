"""Regression tests for selected identities and direct video export."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import imageio_ffmpeg
import numpy as np

from face_core.media import apply_face_effect
from face_core.pipeline import FaceDatabase, plan_video_masks, process_video_selective, selection_match
from face_core.search import scan_faces
from face_core.stream_writer import has_audio
from face_runtime import load_runtime


class ChangingEngine:
    def __init__(self, **kwargs):
        pass

    def detect(self, frame):
        return [SimpleNamespace(box=(12, 12, 32, 32), person=int(float(frame.mean()) >= 60))]

    def feature(self, frame, detection):
        return np.array([1, 0] if detection.person == 0 else [0.1, 0.995], dtype=np.float32)


class CountingEngine:
    calls = 0

    def __init__(self, **kwargs):
        pass

    def detect(self, frame):
        type(self).calls += 1
        return [SimpleNamespace(box=(12, 12, 32, 32))]

    def feature(self, frame, detection):
        return np.array([1, 0], dtype=np.float32)


def make_database():
    db = FaceDatabase()
    image = np.zeros((20, 20, 3), np.uint8)
    db.add_or_update(np.array([1, 0], dtype=np.float32), image)
    db.add_or_update(np.array([0.1, 0.995], dtype=np.float32), image)
    return db


class SelectiveExportTests(unittest.TestCase):
    def test_runtime_exports_current_auto_and_selective_functions(self):
        runtime = load_runtime()
        self.assertIs(runtime.pipeline, load_runtime().pipeline)
        self.assertIs(runtime.pipeline.FaceEngine, runtime.media.FaceEngine)
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "source.mp4", Path(folder) / "output.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 64))
            self.assertTrue(writer.isOpened())
            for index in range(4):
                writer.write(np.full((64, 80, 3), index * 35, dtype=np.uint8))
            writer.release()
            with patch.object(runtime.pipeline, "FaceEngine", CountingEngine):
                runtime.pipeline.process_video_auto_blur(source, output, direct_export=True)
            self.assertGreater(output.stat().st_size, 0)

    def test_cached_search_frames_are_not_inferred_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 64))
            self.assertTrue(writer.isOpened())
            for index in range(6):
                writer.write(np.full((64, 80, 3), index * 35, dtype=np.uint8))
            writer.release()
            with patch("face_core.search.FaceEngine", CountingEngine), patch("face_core.pipeline.FaceEngine", CountingEngine):
                scan = scan_faces(source, scan_fps=5)
                db = scan.group(0.45)
                CountingEngine.calls = 0
                plan_video_masks(source, db, [1], blur_uncertain=False, scan=scan)
            self.assertEqual(CountingEngine.calls, 3)

    def test_position_cannot_override_another_identity(self):
        db = make_database()
        selected, other = selection_match(db, np.array([0.1, 0.995]), {1}, tracked_id=1)
        self.assertIsNone(selected)
        self.assertTrue(other)
        self.assertEqual(selection_match(db, np.array([1, 0]), {1}, tracked_id=2), (1, False))
        self.assertEqual(selection_match(db, np.array([0.75, 0.65]), {1}), (None, False))

    def test_interpolated_mask_does_not_cover_other_person(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 64))
            self.assertTrue(writer.isOpened())
            for index in range(6):
                writer.write(np.full((64, 80, 3), index * 35, dtype=np.uint8))
            writer.release()
            with patch("face_core.pipeline.FaceEngine", ChangingEngine):
                plan = plan_video_masks(source, make_database(), [1], blur_uncertain=False)
            self.assertNotIn(1, plan.protected)
            self.assertEqual(plan.protected[2], ((12, 12, 32, 32),))
            frame = np.random.default_rng(3).integers(0, 256, (64, 80, 3), dtype=np.uint8)
            original = frame.copy()
            for index in range(3):
                boxes = plan.boxes_at(index)
            for box, margin in boxes:
                apply_face_effect(frame, box, {"style": "Gaussian blur", "padding": 0.4}, margin,
                                  plan.protected.get(2, ()))
            np.testing.assert_array_equal(frame[12:44, 12:44], original[12:44, 12:44])
            self.assertFalse(np.array_equal(frame, original))

    def test_direct_export_preserves_frames_size_rate_and_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            silent, source, output = (root / name for name in ("silent.mp4", "source.mp4", "result.mp4"))
            writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(6):
                writer.write(np.random.default_rng(6).integers(0, 256, (64, 80, 3), dtype=np.uint8))
            writer.release()
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(silent),
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6", "-c:v", "copy",
                            "-c:a", "aac", "-shortest", str(source)], check=True)
            with patch("face_core.pipeline.FaceEngine", ChangingEngine):
                process_video_selective(source, output, make_database(), [1], blur_uncertain=False,
                                        direct_export=True, blur_options={"style": "Pixelate"})
            self.assertTrue(has_audio(output))
            self.assertFalse(has_audio(silent))
            cap = cv2.VideoCapture(str(output))
            self.assertEqual(round(cap.get(cv2.CAP_PROP_FPS)), 10)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 80)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 64)
            count = 0
            while cap.read()[0]:
                count += 1
            cap.release()
            self.assertEqual(count, 6)
            probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(output)],
                                   capture_output=True, text=True, errors="replace")
            self.assertIn("Video: h264", probe.stderr)


if __name__ == "__main__":
    unittest.main()
