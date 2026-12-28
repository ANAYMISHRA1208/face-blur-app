"""Cache sampled face observations so grouping can be adjusted without rescanning."""
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from .pipeline import FaceDatabase, FaceTracker, _fps
from .media import FaceEngine, thumbnail


@dataclass
class Observation:
    box: tuple
    feature: np.ndarray
    image: bytes


@dataclass
class FaceScan:
    fps: float
    detection_confidence: float
    samples: list

    def group(self, threshold):
        db = FaceDatabase(threshold, self.detection_confidence)
        tracker = FaceTracker(db, self.fps)
        previous_scene = None
        for index, scene, observations in self.samples:
            if scene != previous_scene:
                tracker.tracks.clear()
                previous_scene = scene
            detections = [SimpleNamespace(box=o.box) for o in observations]
            features = [o.feature for o in observations]
            images = [cv2.imdecode(np.frombuffer(o.image, np.uint8), cv2.IMREAD_COLOR)
                      for o in observations]
            tracker.assign(detections, features, index, images, create=True)
        return db


def scan_faces(video_path, scan_fps=3, detection_confidence=0.65, progress_callback=None):
    if scan_fps <= 0:
        raise ValueError("Scan density must be positive.")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video.")
        fps = _fps(cap)
        stride = max(1, round(fps / scan_fps))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        engine = FaceEngine(recognition=True, detection_confidence=detection_confidence)
        samples, previous, scene, index = [], None, 0, 0
        while True:
            if not cap.grab():
                break
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Could not decode a sampled video frame.")
                gray = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY)
                if previous is not None and float(cv2.absdiff(gray, previous).mean()) > 45:
                    scene += 1
                previous = gray
                observations = []
                for detection in engine.detect(frame):
                    feature = engine.feature(frame, detection)
                    image = cv2.resize(thumbnail(frame, detection.box), (80, 80))
                    encoded, data = cv2.imencode(".jpg", image)
                    if not encoded:
                        raise RuntimeError("Could not encode a face preview.")
                    observations.append(Observation(detection.box, feature, data.tobytes()))
                samples.append((index, scene, observations))
                if progress_callback and total > 0:
                    progress_callback(min(1.0, index / total))
            index += 1
        if not index:
            raise ValueError("The video contains no readable frames.")
        if progress_callback:
            progress_callback(1.0)
        return FaceScan(fps, detection_confidence, samples)
    finally:
        cap.release()
