"""Check video export with and without a source audio track."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from utils import export_video


class ExportTests(unittest.TestCase):
    def test_audio_is_preserved_when_present(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            silent = root / "silent.mp4"
            writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            source = root / "audio.mp4"
            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(silent), "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
                "-c:v", "copy", "-c:a", "aac", "-shortest", str(source),
            ], check=True)
            self.assertTrue(export_video(source, silent, root / "with_audio.mp4"))
            self.assertFalse(export_video(silent, silent, root / "without_audio.mp4"))
            self.assertGreater((root / "with_audio.mp4").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
