"""Image processing, OpenCV face models and browser-compatible video export."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import os
import subprocess
import tempfile
import threading
import urllib.request

import cv2
import imageio_ffmpeg
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DETECTOR_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
_MODEL_LOCK = threading.Lock()
_MODEL_SOURCES = {
    DETECTOR_MODEL: (
        "face_detection_yunet",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    RECOGNIZER_MODEL: (
        "face_recognition_sface",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def ensure_model(path):
    """Download a missing OpenCV Zoo model once and verify its checksum."""
    with _MODEL_LOCK:
        if path.is_file():
            return
        directory, expected = _MODEL_SOURCES[path]
        url = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{directory}/{path.name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = output.name
                with urllib.request.urlopen(url, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("Downloaded face model checksum did not match.")
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    landmarks: np.ndarray


class FaceEngine:
    """Detect faces with YuNet and optionally compare aligned SFace features."""

    def __init__(self, recognition=False, detection_confidence=0.8):
        ensure_model(DETECTOR_MODEL)
        self.detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (320, 320), detection_confidence, 0.3, 5000)
        self.recognizer = None
        if recognition:
            ensure_model(RECOGNIZER_MODEL)
            self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")

    def detect(self, frame):
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        scale = min(1.0, 960 / max(width, height))
        if scale < 1:
            small = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        else:
            small = frame
        sh, sw = small.shape[:2]
        # YuNet expects an input size divisible by 32.
        padded = cv2.copyMakeBorder(small, 0, (-sh) % 32, 0, (-sw) % 32, cv2.BORDER_CONSTANT)
        self.detector.setInputSize((padded.shape[1], padded.shape[0]))
        _, faces = self.detector.detect(padded)
        if faces is None:
            return []
        results = []
        for face in faces:
            row = face.copy()
            row[0:14:2] *= width / sw
            row[1:14:2] *= height / sh
            x, y, w, h = row[:4]
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
            if x2 > x1 and y2 > y1:
                results.append(Detection((x1, y1, x2 - x1, y2 - y1), row))
        return results

    def feature(self, frame, detection):
        if self.recognizer is None:
            raise RuntimeError("Face recognition was not initialized.")
        aligned = self.recognizer.alignCrop(frame, detection.landmarks)
        feature = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = np.linalg.norm(feature)
        if norm <= 0:
            raise ValueError("Could not extract a face feature.")
        return feature / norm


def expand_box(box, shape, margin=0.2):
    x, y, w, h = box
    height, width = shape[:2]
    x1, y1 = max(0, int(x - w * margin)), max(0, int(y - h * margin))
    x2, y2 = min(width, math.ceil(x + w * (1 + margin))), min(height, math.ceil(y + h * (1 + margin)))
    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)


def apply_blur(frame, box, intensity="high", pixelate=False, protected_boxes=()):
    x, y, w, h = box
    roi = frame[y:y + h, x:x + w]
    if roi.size == 0:
        return
    original = roi.copy() if protected_boxes else None
    if pixelate:
        blocks = {"low": 16, "medium": 10, "high": 6}.get(intensity, 6)
        small = cv2.resize(roi, (max(1, min(w, blocks)), max(1, min(h, blocks))), interpolation=cv2.INTER_AREA)
        roi[:] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        fraction = {"low": 0.20, "medium": 0.35, "high": 0.55}.get(intensity, 0.55)
        kernel = min(151, max(3, int(min(w, h) * fraction) | 1))
        roi[:] = cv2.GaussianBlur(roi, (kernel, kernel), 0)
    for px, py, pw, ph in protected_boxes:
        left, top = max(0, int(px - x)), max(0, int(py - y))
        right, bottom = min(w, int(px + pw - x)), min(h, int(py + ph - y))
        if right > left and bottom > top:
            roi[top:bottom, left:right] = original[top:bottom, left:right]


def apply_face_effect(frame, box, options, temporal_margin=0.20, protected_boxes=()):
    """Apply a configurable effect while fully covering the detected face box."""
    padding = max(0, options.get("padding", 0.25)) + max(0, temporal_margin - 0.20)
    if options.get("shape") == "Square":
        bx, by, bw, bh = box
        side = max(bw, bh)
        box = (bx + (bw - side) / 2, by + (bh - side) / 2, side, side)
    x, y, w, h = expand_box(box, frame.shape, padding)
    if w < 1 or h < 1:
        return
    roi = frame[y:y + h, x:x + w]
    strength = min(100, max(20, options.get("strength", 90)))
    if options.get("style") == "Pixelate":
        blocks = max(2, round(18 - 0.15 * strength))
        small = cv2.resize(roi, (min(w, blocks), min(h, blocks)), interpolation=cv2.INTER_AREA)
        effect = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        kernel = min(151, max(3, int(min(w, h) * (0.12 + strength * 0.0045)) | 1))
        effect = cv2.GaussianBlur(roi, (kernel, kernel), 0)
    mask = np.zeros((h, w), np.uint8)
    shape = options.get("shape", "Rounded")
    if shape == "Oval":
        cv2.ellipse(mask, ((w - 1) // 2, (h - 1) // 2),
                    (max(1, w // 2), max(1, h // 2)), 0, 0, 360, 255, -1)
    elif shape == "Rounded":
        radius = min(w, h) // 5
        cv2.rectangle(mask, (radius, 0), (w - 1 - radius, h - 1), 255, -1)
        cv2.rectangle(mask, (0, radius), (w - 1, h - 1 - radius), 255, -1)
        for cx in (radius, w - 1 - radius):
            for cy in (radius, h - 1 - radius):
                cv2.circle(mask, (cx, cy), radius, 255, -1)
    else:
        mask.fill(255)
    feather = min(w, h) * max(0, options.get("feather", 0.10))
    if feather > 0:
        # A zero border also makes feathering work for a rectangular mask.
        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        alpha = np.minimum(1.0, distance / feather) * (mask > 0)
    else:
        alpha = (mask > 0).astype(np.float32)
    bx, by, bw, bh = box
    x1, y1 = max(0, math.floor(bx - x)), max(0, math.floor(by - y))
    x2, y2 = min(w, math.ceil(bx + bw - x)), min(h, math.ceil(by + bh - y))
    alpha[y1:y2, x1:x2] = 1.0
    # A padded or interpolated track may pass over a different, identified face.
    # Keep that face clear even when the target's blur extends into its area.
    for px, py, pw, ph in protected_boxes:
        left, top = max(0, math.floor(px - x)), max(0, math.floor(py - y))
        right, bottom = min(w, math.ceil(px + pw - x)), min(h, math.ceil(py + ph - y))
        if right > left and bottom > top:
            alpha[top:bottom, left:right] = 0
    alpha = alpha[..., None]
    roi[:] = np.clip(effect * alpha + roi * (1 - alpha), 0, 255).astype(np.uint8)


def thumbnail(frame, box):
    x, y, w, h = expand_box(box, frame.shape, 0.12)
    return cv2.resize(frame[y:y + h, x:x + w], (120, 120))


def export_video(original_path, silent_path, output_path):
    """Encode H.264/AAC and preserve the first source audio track when present."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(silent_path), "-i", str(original_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:a", "aac", "-movflags", "+faststart", str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode:
        raise RuntimeError("Video export failed: " + result.stderr.strip()[-1200:])
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(original_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    return "Audio:" in probe.stderr
