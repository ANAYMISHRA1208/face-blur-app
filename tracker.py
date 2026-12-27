"""Automatic and selective video processing with temporal face tracking."""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from utils import FaceEngine, apply_blur, apply_face_effect, expand_box, thumbnail
from temporal_masks import MaskPlan


@dataclass
class UniqueFace:
    face_id: int
    thumbnail: np.ndarray
    features: list = field(default_factory=list)


class FaceDatabase:
    """Store several observations per person for matching after a gap."""
    def __init__(self, threshold=0.45, detection_confidence=0.65):
        self.threshold = threshold
        self.detection_confidence = detection_confidence
        self.faces = []
        self._next_id = 1

    def score(self, face, feature):
        return max(float(np.dot(feature, sample)) for sample in face.features)

    def match(self, feature, excluded=()):
        candidates = [(self.score(face, feature), face.face_id)
                      for face in self.faces if face.face_id not in excluded]
        if not candidates:
            return None
        score, face_id = max(candidates)
        return face_id if score >= self.threshold else None

    def get(self, face_id):
        return next((face for face in self.faces if face.face_id == face_id), None)

    def remember(self, face_id, feature):
        face = self.get(face_id)
        if face is not None and len(face.features) < 8 and self.score(face, feature) < 0.95:
            face.features.append(feature.copy())

    def add_or_update(self, feature, image, excluded=()):
        face_id = self.match(feature, excluded)
        if face_id is None:
            face_id = self._next_id
            self._next_id += 1
            self.faces.append(UniqueFace(face_id, image, [feature.copy()]))
        else:
            self.remember(face_id, feature)
        return face_id

    def merge_faces(self, ids):
        """Combine user-confirmed duplicate entries and retain the lowest ID."""
        ids = set(ids)
        if len(ids) < 2 or any(self.get(i) is None for i in ids):
            raise ValueError("Select at least two existing face entries.")
        keep = min(ids)
        target = self.get(keep)
        samples = [f.copy() for face in self.faces if face.face_id in ids for f in face.features]
        # Keep a spread of observations from the merged entries.
        if len(samples) > 8:
            samples = [samples[i] for i in np.linspace(0, len(samples) - 1, 8, dtype=int)]
        target.features = samples
        self.faces = [face for face in self.faces if face.face_id not in ids or face.face_id == keep]
        return keep


def _center(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2], dtype=float)


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return overlap / max(1, aw * ah + bw * bh - overlap)


@dataclass
class Track:
    box: tuple
    feature: np.ndarray
    frame_index: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))


class FaceTracker:
    """Associate nearby observations over time, then reidentify after gaps."""
    def __init__(self, db, fps=25):
        self.db = db
        self.max_gap = max(3, round(fps * 0.5))
        self.tracks = {}
        self.previous_scene = None

    def observe_scene(self, frame):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.previous_scene is not None:
            difference = float(cv2.absdiff(gray, self.previous_scene).mean())
            if difference > 45:
                self.tracks.clear()
        self.previous_scene = gray

    def assign(self, detections, features, frame_index, images=None, create=False, reject_ambiguous=False):
        self.tracks = {i: t for i, t in self.tracks.items()
                       if 0 < frame_index - t.frame_index <= self.max_gap}
        assigned = {}
        used = set()
        candidates = []
        for face_id, track in self.tracks.items():
            gap = frame_index - track.frame_index
            x, y, w, h = track.box
            shift = np.clip(track.velocity * gap, [-w, -h], [w, h])
            predicted = (x + shift[0], y + shift[1], w, h)
            for j, (detection, feature) in enumerate(zip(detections, features)):
                box = detection.box
                ratio = min(w, box[2]) / max(w, box[2], 1) * min(h, box[3]) / max(h, box[3], 1)
                if ratio < 0.35:
                    continue
                overlap = _iou(predicted, box)
                distance = np.linalg.norm(_center(predicted) - _center(box)) / max(1, math.sqrt(w * h))
                similarity = float(np.dot(track.feature, feature))
                # A strong spatial match allows a gradual change in head pose.
                if (overlap >= 0.55 and similarity >= 0.05) or (
                    (overlap >= 0.15 or distance < 0.55) and similarity >= 0.22
                ):
                    score = 0.55 * similarity + 0.35 * overlap + 0.10 * max(0, 1 - distance)
                    candidates.append((score, face_id, j))
        for _, face_id, j in sorted(candidates, reverse=True):
            if face_id not in used and j not in assigned:
                assigned[j] = face_id
                used.add(face_id)

        # Match remaining detections against stored observations, one person per frame.
        global_candidates = []
        for j, feature in enumerate(features):
            if j in assigned:
                continue
            scores = sorted(((self.db.score(face, feature), face.face_id) for face in self.db.faces),
                            reverse=True)
            if reject_ambiguous:
                if not scores or scores[0][0] < self.db.threshold:
                    continue
                if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.06:
                    continue
                scores = scores[:1]
            for score, face_id in scores:
                if face_id not in used and score >= self.db.threshold:
                    global_candidates.append((score, face_id, j))
        for _, face_id, j in sorted(global_candidates, reverse=True):
            if face_id not in used and j not in assigned:
                assigned[j] = face_id
                used.add(face_id)
        if create:
            for j, feature in enumerate(features):
                if j not in assigned:
                    assigned[j] = self.db.add_or_update(feature, images[j], excluded=used)
                    used.add(assigned[j])
        for j, face_id in assigned.items():
            previous = self.tracks.get(face_id)
            velocity = np.zeros(2)
            if previous is not None:
                gap = frame_index - previous.frame_index
                measured = (_center(detections[j].box) - _center(previous.box)) / gap
                velocity = 0.5 * previous.velocity + 0.5 * measured
            self.tracks[face_id] = Track(detections[j].box, features[j], frame_index, velocity)
            if create:
                self.db.remember(face_id, features[j])
        return [assigned.get(j) for j in range(len(detections))]


def _fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if math.isfinite(fps) and fps > 0 else 25.0


def extract_unique_faces(video_path, sample_every_n_frames=2, threshold=0.45, progress_callback=None,
                         detection_confidence=0.65):
    if sample_every_n_frames < 1:
        raise ValueError("Frame sampling interval must be at least 1.")
    engine = FaceEngine(recognition=True, detection_confidence=detection_confidence)
    db = FaceDatabase(threshold, detection_confidence)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video.")
        tracker = FaceTracker(db, _fps(cap))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Keep short intervals for continuity even when the user samples sparsely.
        stride = min(sample_every_n_frames, 3)
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                tracker.observe_scene(frame)
                detections = engine.detect(frame)
                features = [engine.feature(frame, d) for d in detections]
                images = [thumbnail(frame, d.box) for d in detections]
                tracker.assign(detections, features, index, images, create=True)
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


def should_blur_face(db, face_id, feature, selected, blur_uncertain, keep_selected=False):
    if keep_selected:
        face = db.get(face_id)
        if face_id not in selected or face is None:
            return True
        own_score = db.score(face, feature)
        other_scores = [db.score(f, feature) for f in db.faces if f.face_id != face_id]
        return (own_score < db.threshold + 0.05 or
                bool(other_scores and own_score - max(other_scores) < 0.08))
    if face_id in selected:
        return True
    if not blur_uncertain:
        return False
    if face_id is None:
        return True
    face = db.get(face_id)
    if face is None:
        return True
    own_score = db.score(face, feature)
    if own_score < db.threshold:
        return True
    selected_scores = [db.score(f, feature) for f in db.faces if f.face_id in selected]
    return bool(selected_scores and max(selected_scores) >= db.threshold - 0.10
                and own_score - max(selected_scores) < 0.10)


def plan_video_masks(video_path, db=None, selected_ids=None, blur_uncertain=True, progress_callback=None,
                     keep_selected=False, tracking_options=None, detection_confidence=0.8):
    """Inspect every frame before rendering so gaps can be filled in both directions."""
    engine = FaceEngine(recognition=db is not None,
                        detection_confidence=db.detection_confidence if db is not None else detection_confidence)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video.")
        fps = _fps(cap)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        plan = MaskPlan(fps, **(tracking_options or {}))
        tracker = FaceTracker(db, fps) if db is not None else None
        selected = set(selected_ids or ())
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = engine.detect(frame)
            if tracker is None:
                observations = [(d.box, None) for d in detections]
            else:
                tracker.observe_scene(frame)
                features = [engine.feature(frame, d) for d in detections]
                ids = tracker.assign(detections, features, index, reject_ambiguous=True)
                observations = [(d.box, face_id if face_id in selected else None)
                                for d, face_id, feature in zip(detections, ids, features)
                                if should_blur_face(db, face_id, feature, selected, blur_uncertain, keep_selected)]
            plan.add_frame(index, frame, observations)
            index += 1
            if progress_callback and total > 0:
                progress_callback(0.55 * min(index / total, 1.0))
        if not index:
            raise ValueError("The video contains no readable frames.")
        plan.finish(index)
        return plan
    finally:
        cap.release()


def _process_video(video_path, output_path, db=None, selected_ids=None, intensity="high",
                   pixelate=False, progress_callback=None, blur_uncertain=True,
                   keep_selected=False, blur_options=None, tracking_options=None, detection_confidence=0.8):
    plan = plan_video_masks(video_path, db, selected_ids, blur_uncertain, progress_callback,
                            keep_selected, tracking_options, detection_confidence)
    cap = cv2.VideoCapture(str(video_path))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError("Could not reopen the uploaded video.")
        fps = _fps(cap)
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
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError("Video dimensions changed during processing.")
            # Includes interpolated and padded masks on frames without a detection.
            for box, margin in plan.boxes_at(index):
                if blur_options is None:
                    apply_blur(frame, expand_box(box, frame.shape, margin), intensity, pixelate)
                else:
                    apply_face_effect(frame, box, blur_options, margin)
            if out_width != width or out_height != height:
                frame = cv2.copyMakeBorder(frame, 0, out_height - height, 0, out_width - width, cv2.BORDER_REPLICATE)
            writer.write(frame)
            index += 1
            if progress_callback and total > 0:
                progress_callback(0.55 + 0.45 * min(index / total, 1.0))
        if not index:
            raise ValueError("The video contains no readable frames.")
        if progress_callback:
            progress_callback(1.0)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return output_path


def process_video_auto_blur(video_path, output_path, blur_intensity="high", use_pixelate=False, progress_callback=None,
                            blur_options=None, tracking_options=None, detection_confidence=0.8):
    return _process_video(video_path, output_path, intensity=blur_intensity, pixelate=use_pixelate,
                          progress_callback=progress_callback, blur_options=blur_options,
                          tracking_options=tracking_options, detection_confidence=detection_confidence)


def process_video_selective(video_path, output_path, db, selected_ids, blur_intensity="high",
                            use_pixelate=False, progress_callback=None, blur_uncertain=True,
                            keep_selected=False, blur_options=None, tracking_options=None):
    return _process_video(video_path, output_path, db=db, selected_ids=selected_ids,
                          intensity=blur_intensity, pixelate=use_pixelate, progress_callback=progress_callback,
                          blur_uncertain=blur_uncertain, keep_selected=keep_selected,
                          blur_options=blur_options, tracking_options=tracking_options)
