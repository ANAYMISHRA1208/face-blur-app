"""Write processed frames directly to a browser-ready MP4."""
import subprocess
import tempfile
import re

import imageio_ffmpeg
import numpy as np


def source_audio_codec(path):
    probe = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    match = re.search(r"Audio:\s*([^\s,]+)", probe.stderr)
    return match.group(1) if match else None


def has_audio(path):
    return source_audio_codec(path) is not None


class FFmpegWriter:
    """Encode once at the source size and frame rate, with the source audio."""

    def __init__(self, source, output, fps, size):
        width, height = size
        self.size = size
        self.errors = tempfile.TemporaryFile()
        audio_options = (["-c:a", "copy"] if source_audio_codec(source) == "aac"
                         else ["-c:a", "aac", "-b:a", "320k"])
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
            "-r", f"{fps:.12g}", "-i", "pipe:0", "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        ] + audio_options + ["-movflags", "+faststart", str(output)]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self.errors,
                                            stdout=subprocess.DEVNULL, bufsize=1024 * 1024)
        except Exception:
            self.errors.close()
            raise
        self.finished = False

    def write(self, frame):
        if frame.dtype != np.uint8 or frame.shape != (self.size[1], self.size[0], 3):
            raise ValueError("Invalid frame for video encoder.")
        try:
            self.process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        except (BrokenPipeError, OSError) as exc:
            self.finish()
            raise RuntimeError("Video encoder stopped unexpectedly.") from exc

    def finish(self):
        if self.finished:
            return
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        code = self.process.wait()
        self.errors.seek(0)
        message = self.errors.read().decode("utf-8", errors="replace").strip()
        self.errors.close()
        self.finished = True
        if code:
            raise RuntimeError("Video export failed: " + message[-1200:])

    def abort(self):
        if self.finished:
            return
        self.process.kill()
        self.process.wait()
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        self.errors.close()
        self.finished = True
