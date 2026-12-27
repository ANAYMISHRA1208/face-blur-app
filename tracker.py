"""Automatic and selective video processing."""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from utils import FaceEngine, apply_blur, expand_box, thumbnail


@dataclass
class UniqueFace:
    face_id: int
    thumbnail: np.ndarray
    features: list = field(default_factory=list)


class FaceDatabase:
    """Match normalized face embeddings by cosine similarity."""
    def __init__(self, threshold=0.45):
        self.threshold = threshold
        self.faces = []

    def match(self, feature):
        best_id, best_score = None, -1.0
        for face in self.faces:
            score = max(float(np.dot(feature, sample)) for sample in face.features)
            if score > best_score:
                best_id, best_score = face.face_id, score
        return best_id if best_score >= self.threshold else None

    def add_or_update(self, feature, image):
        face_id = self.match(feature)
        if face_id is None:
            face_id = len(self.faces) + 1
            self.faces.append(UniqueFace(face_id, image, [feature]))
        else:
            face = self.faces[face_id - 1]
            # Retain a small set of varied observations.
            if len(face.features) < 5 and max(float(np.dot(feature, f)) for f in face.features) < 0.95:
                face.features.append(feature)
        return face_id


def extract_unique_faces(video_path, sample_every_n_frames=15, threshold=0.45, progress_callback=None):
    if sample_every_n_frames < 1:
        raise ValueError("Frame sampling interval must be at least 1.")
    engine = FaceEngine(recognition=True)
    db = FaceDatabase(threshold)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Spread a maximum of roughly 600 samples across the full video.
        stride = max(sample_every_n_frames, math.ceil(total / 600) if total > 0 else 1)
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                for detection in engine.detect(frame):
                    feature = engine.feature(frame, detection)
                    db.add_or_update(feature, thumbnail(frame, detection.box))
                if progress_callback and total > 0:
                    progress_callback(min(index / total, 1.0))
            index += 1
        if index == 0:
            raise ValueError("The video contains no readable frames.")
        if progress_callback:
            progress_callback(1.0)
        return db
    finally:
        cap.release()


def _process_video(video_path, output_path, db=None, selected_ids=None, intensity="high",
                   pixelate=False, progress_callback=None):
    engine = FaceEngine(recognition=db is not None)
    cap = cv2.VideoCapture(str(video_path))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise ValueError("The video has invalid dimensions.")
        out_width, out_height = width + width % 2, height + height % 2
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (out_width, out_height))
        if not writer.isOpened():
            raise RuntimeError("Could not initialize the video encoder.")
        selected_ids = set(selected_ids or ())
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Match against the untouched frame before applying any blur.
            boxes = []
            for detection in engine.detect(frame):
                if db is None or db.match(engine.feature(frame, detection)) in selected_ids:
                    boxes.append(expand_box(detection.box, frame.shape))
            for box in boxes:
                apply_blur(frame, box, intensity, pixelate)
            if frame.shape[:2] != (height, width):
                raise ValueError("Video dimensions changed during processing.")
            if out_width != width or out_height != height:
                frame = cv2.copyMakeBorder(frame, 0, out_height - height, 0, out_width - width, cv2.BORDER_REPLICATE)
            writer.write(frame)
            index += 1
            if progress_callback and total > 0:
                progress_callback(min(index / total, 1.0))
        if not index:
            raise ValueError("The video contains no readable frames.")
        if progress_callback:
            progress_callback(1.0)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return output_path


def process_video_auto_blur(video_path, output_path, blur_intensity="high", use_pixelate=False, progress_callback=None):
    return _process_video(video_path, output_path, intensity=blur_intensity, pixelate=use_pixelate,
                          progress_callback=progress_callback)


def process_video_selective(video_path, output_path, db, selected_ids, blur_intensity="high",
                            use_pixelate=False, progress_callback=None):
    return _process_video(video_path, output_path, db=db, selected_ids=selected_ids,
                          intensity=blur_intensity, pixelate=use_pixelate, progress_callback=progress_callback)
