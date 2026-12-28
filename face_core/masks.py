"""Temporal masks for continuous face blurring across missed detections."""
from array import array
from bisect import bisect_left
from dataclasses import dataclass, field
import math

import cv2
import numpy as np


def _center(box):
    x, y, w, h = box
    return np.array((x + w / 2, y + h / 2), dtype=float)


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return overlap / max(1, aw * ah + bw * bh - overlap)


@dataclass
class MaskTrack:
    key: object
    scene_start: int
    frames: array = field(default_factory=lambda: array("I"))
    boxes: array = field(default_factory=lambda: array("f"))
    scene_end: int = -1
    start: int = 0
    end: int = 0

    def add(self, index, box):
        self.frames.append(index)
        self.boxes.extend(float(v) for v in box)

    def box(self, i):
        return np.array(self.boxes[4 * i:4 * i + 4], dtype=float)

    def velocity(self, at_start=False):
        n = len(self.frames)
        if n < 2:
            return np.zeros(4)
        a, b = (0, 1) if at_start else (n - 2, n - 1)
        return (self.box(b) - self.box(a)) / max(1, self.frames[b] - self.frames[a])

    def predict(self, index):
        last = self.box(len(self.frames) - 1)
        shift = self.velocity() * (index - self.frames[-1])
        shift[0] = np.clip(shift[0], -last[2], last[2])
        shift[1] = np.clip(shift[1], -last[3], last[3])
        shift[2:] = 0
        return last + shift

    def at(self, index, padding, fps):
        pos = bisect_left(self.frames, index)
        if pos < len(self.frames) and self.frames[pos] == index:
            return self.box(pos), 0.20
        if 0 < pos < len(self.frames):
            left, right = self.frames[pos - 1], self.frames[pos]
            fraction = (index - left) / (right - left)
            box = self.box(pos - 1) * (1 - fraction) + self.box(pos) * fraction
            margin = 0.20 + min(0.30, (right - left) / max(1, fps) * 0.25)
            return box, margin
        first = pos == 0
        anchor = 0 if first else len(self.frames) - 1
        box = self.box(anchor)
        delta = index - self.frames[anchor]
        shift = self.velocity(at_start=first) * delta
        shift[0] = np.clip(shift[0], -box[2] * 0.5, box[2] * 0.5)
        shift[1] = np.clip(shift[1], -box[3] * 0.5, box[3] * 0.5)
        shift[2:] = 0
        return box + shift, 0.20 + 0.30 * min(1, abs(delta) / max(1, padding))


class MaskPlan:
    """Build compact tracks, interpolate gaps and pad each track's ends."""
    def __init__(self, fps, padding_seconds=0.5, max_gap_seconds=1.25):
        self.fps = fps
        self.padding = max(1, math.ceil(fps * padding_seconds))
        self.max_gap = max(2, math.ceil(fps * max_gap_seconds))
        self.tracks = []
        self.active = []
        self.scene_tracks = []
        self.scene_start = 0
        self.previous_scene = None
        self.previous_histogram = None
        self.events = []
        self.render_active = []
        self.event_index = 0
        self.protected = {}

    def add_frame(self, index, frame, observations, protected_boxes=()):
        if protected_boxes:
            self.protected[index] = tuple(protected_boxes)
        gray = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        histogram = np.bincount((gray.ravel() // 16), minlength=16).astype(float) / gray.size
        cut = False
        if self.previous_scene is not None:
            difference = float(cv2.absdiff(gray, self.previous_scene).mean())
            histogram_change = float(np.abs(histogram - self.previous_histogram).sum()) / 2
            cut = difference > 100 or (difference > 70 and histogram_change > 0.45)
        if cut:
            self._end_scene(index - 1)
            self.active = []
            self.scene_tracks = []
            self.scene_start = index
        self.previous_scene = gray
        self.previous_histogram = histogram
        self.active = [t for t in self.active if index - t.frames[-1] <= self.max_gap]
        if protected_boxes:
            # Do not join a target track across a clearly different person.
            self.active = [t for t in self.active
                           if not any(_iou(t.predict(index), box) >= 0.35 for box in protected_boxes)]
        candidates = []
        for i, track in enumerate(self.active):
            predicted = track.predict(index)
            for j, (box, key) in enumerate(observations):
                if track.key is not None and key is not None and track.key != key:
                    continue
                overlap = _iou(predicted, box)
                scale = max(1, math.sqrt(max(1, predicted[2] * predicted[3])))
                distance = float(np.linalg.norm(_center(predicted) - _center(box)) / scale)
                ratio = min(predicted[2], box[2]) / max(1, predicted[2], box[2]) * min(predicted[3], box[3]) / max(1, predicted[3], box[3])
                if ratio >= 0.30 and (overlap >= 0.08 or distance <= 1.0):
                    same_key = track.key is not None and track.key == key
                    score = overlap + 0.35 * max(0, 1 - distance) + (0.4 if same_key else 0)
                    candidates.append((score, i, j))
        used_tracks, used_observations = set(), set()
        for _, i, j in sorted(candidates, reverse=True):
            if i in used_tracks or j in used_observations:
                continue
            track = self.active[i]
            box, key = observations[j]
            track.add(index, box)
            if track.key is None and key is not None:
                track.key = key
            used_tracks.add(i)
            used_observations.add(j)
        for j, (box, key) in enumerate(observations):
            if j not in used_observations:
                track = MaskTrack(key, self.scene_start)
                track.add(index, box)
                self.tracks.append(track)
                self.active.append(track)
                self.scene_tracks.append(track)

    def _end_scene(self, end):
        for track in self.scene_tracks:
            track.scene_end = end

    def finish(self, frame_count):
        self._end_scene(frame_count - 1)
        for track in self.tracks:
            track.start = max(track.scene_start, track.frames[0] - self.padding)
            track.end = min(track.scene_end, track.frames[-1] + self.padding)
        self.events = sorted(self.tracks, key=lambda track: track.start)
        self.render_active = []
        self.event_index = 0

    def boxes_at(self, index):
        while self.event_index < len(self.events) and self.events[self.event_index].start <= index:
            self.render_active.append(self.events[self.event_index])
            self.event_index += 1
        self.render_active = [t for t in self.render_active if t.end >= index]
        return [t.at(index, self.padding, self.fps) for t in self.render_active]
