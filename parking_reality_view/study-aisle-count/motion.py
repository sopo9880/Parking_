"""Short-lived moving tracks. Unassigned parked detections have no persistent ID."""
from collections import deque
from dataclasses import dataclass, field
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study-moving-count"))
from flow import supported
from tracks import Box, signal

SIZE = (864, 486)
FLOW_MIN = .075
FALLBACK_MIN = .12
MAX_GAP_S = 2.5
PAUSE_S = 12


def anchors(boxes):
    return np.stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]), axis=-1)


def widths(boxes):
    return np.maximum(boxes[:, 2] - boxes[:, 0], 14)


def match(left, right, limit):
    if not len(left) or not len(right):
        return {}
    left, right = np.array(left), np.array(right)
    scale = np.maximum(widths(left)[:, None], widths(right))
    separation = np.linalg.norm(anchors(left)[:, None] - anchors(right), axis=2) / scale
    ratio = scale / np.minimum(widths(left)[:, None], widths(right))
    intersection = np.maximum(0, np.minimum(left[:, None, 2:4], right[:, 2:4])
                              - np.maximum(left[:, None, :2], right[:, :2])).prod(axis=2)
    union = ((left[:, 2:4] - left[:, :2]).prod(axis=1)[:, None]
             + (right[:, 2:4] - right[:, :2]).prod(axis=1) - intersection)
    costs = separation + .22 * (1 - intersection / np.maximum(1, union))
    costs += .13 * (left[:, None, 5] != right[:, 5])
    costs[(ratio > 2.6) | (separation > limit)] = 99
    return {i: j for i, j in zip(*linear_sum_assignment(costs)) if costs[i, j] < 1.05}


def as_box(row):
    return Box(row[:4], int(row[5]), float(row[4]), np.zeros(48))


def position(row):
    return np.array([(row[0] + row[2]) / 2, row[3]])


@dataclass
class Episode:
    number: int
    path: list
    origin_hint: str
    still_since: float
    steady_box: np.ndarray
    previous_box: np.ndarray
    born_using: str
    seen_aisle: bool = False

    @property
    def last(self):
        return self.path[-1][0]

    @property
    def box(self):
        return self.previous_box


@dataclass
class Tracker:
    fps: int
    lookup: object = None
    active: dict = field(default_factory=dict)
    finished: list = field(default_factory=list)
    refs: deque = field(default_factory=deque)
    variant: str = "assisted"
    allocated: int = 0
    association_guard: object = None

    def close(self, episode, t, reason):
        if episode.seen_aisle or self.lookup is None:
            self.finished.append({"id": episode.number, "first_s": episode.path[0][0],
                                  "last_s": episode.last, "decision_s": t,
                                  "origin_hint": episode.origin_hint,
                                  "path": episode.path, "reason": reason, "birth": episode.born_using})
        del self.active[episode.number]

    def cell(self, row):
        return self.lookup(position(row)) if self.lookup else "A"

    def step(self, t, boxes, gray):
        ratio = int(self.fps)
        boxes = np.asarray(boxes, dtype=np.float32).reshape((-1, 6))
        for track in tuple(self.active.values()):
            if t - track.last > MAX_GAP_S:
                self.close(track, t, "LOST")
            elif t - track.path[0][0] > 125:
                self.close(track, t, "TIMEOUT")
        tracks = list(self.active.values())
        claims = match([track.box for track in tracks], boxes, min(.75, .33 + 1 / ratio))
        if self.association_guard is not None:
            claims = self.association_guard.filter(t, tracks, boxes, claims)
        used = set(claims.values())
        for i, j in claims.items():
            track, row = tracks[i], boxes[j]
            if np.linalg.norm(position(track.steady_box) - position(row)) > max(5., .065 * widths(boxes[j:j+1])[0]):
                track.still_since, track.steady_box = t, row
            track.previous_box = row
            track.path.append((t, row.tolist()))
            track.seen_aisle |= self.cell(row) == "A"
            if t - track.still_since >= (PAUSE_S if self.cell(row) == "P" or not self.lookup else 17):
                self.close(track, t, "STILL")
        # Only a rolling one-second pool of anonymous detections is retained.
        while self.refs and self.refs[0][0] < t - 1.01:
            self.refs.popleft()
        if self.refs and t - self.refs[0][0] >= .49:
            self.spawn(t, boxes, gray, used, tracks)
        self.refs.append((t, boxes, gray))
        if self.association_guard is not None:
            self.association_guard.observe(t, boxes)

    def spawn(self, t, boxes, gray, used, tracks):
        past, previous, then = self.refs[0]
        free = [j for j in range(len(boxes)) if j not in used]
        earlier = previous[[not any(np.linalg.norm(position(row) - position(track.box)) <
                                    max(12, (row[2] - row[0]) * .35) for track in tracks
                                    if t - track.last < 1.6) for row in previous]]
        for i, j in match(earlier, boxes[free], .95).items():
            old, row = earlier[i], boxes[free[j]]
            shift = np.linalg.norm(position(row) - position(old))
            width = max(14, old[2]-old[0], row[2]-row[0])
            if shift < max(4, width * FLOW_MIN) or abs(np.median(gray) - np.median(then)) > 17:
                continue
            old_box, new_box = as_box(old), as_box(row)
            local_change = signal(then, gray, new_box, old_box)
            if local_change < .07:
                continue
            good_flow = supported(then, gray, old_box, new_box)
            if not good_flow and (self.variant != "assisted" or shift < width * FALLBACK_MIN or local_change < .13):
                continue
            here, start = self.cell(row), self.cell(old)
            # An incident is kept only after a supported aisle observation.
            self.allocated += 1
            self.active[self.allocated] = Episode(self.allocated, [(past,old.tolist()), (t,row.tolist())],
                start, t, row, row, "flow" if good_flow else "box_pixel", "A" in (start, here))

    def finish(self, t):
        for track in tuple(self.active.values()):
            self.close(track, t, "RECORDING_END")
