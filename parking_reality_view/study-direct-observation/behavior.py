"""Causal local behavior from short YOLO contact-proxy tracks. No site boundary."""
from collections import deque
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    box: np.ndarray
    tick: int
    history: deque = field(default_factory=lambda: deque(maxlen=64))
    stop: np.ndarray | None = None
    moved: bool = False
    started: int = 0


def contact(box):
    left, top, right, bottom = box
    return np.array([(left + right) / 2, bottom])


def span(box):
    return max(12., box[2] - box[0])


def is_clipped(box):
    return box[0] <= 3 or box[1] <= 3 or box[2] >= 477 or box[3] >= 267


def iou(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    overlap = np.prod(size)
    return overlap / max(1, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap)


def compare(a, b):
    dist = np.linalg.norm(contact(a) - contact(b)) / max(span(a), span(b))
    ratio = max(span(a), span(b)) / min(span(a), span(b))
    if dist > .65 or ratio > 2:
        return 10.
    return dist + .25 * (1 - iou(a, b))


def step(track, tick, box):
    if tick != track.tick + 1:
        # A gap cannot confirm a stop or a position leave.
        track.history.clear()
        track.stop = None
        track.moved = False
        track.started = tick
    point = contact(box)
    track.box, track.tick = box, tick
    track.history.append((tick, point, not is_clipped(box)))
    width = span(box)
    points = list(track.history)
    if not points[-1][2]:
        return None
    if len(points) >= 5 and all(x[2] for x in points[-5:]):
        track.moved |= np.linalg.norm(point - points[-5][1]) > .35 * width
    if track.stop is not None and len(points) >= 4 and all(x[2] for x in points[-4:]):
        movement = np.array([x[1] - track.stop for x in points[-4:]])
        substantial = (np.linalg.norm(movement, axis=1) > .55 * width).all()
        if substantial and (movement @ movement[-1] > 0).all():
            anchor = track.stop
            track.stop = None
            track.started = tick
            track.moved = True
            return "POSITION_LEFT_CANDIDATE", anchor
    if len(points) < 9 or track.stop is not None:
        return None
    sample = points[-9:]
    if not all(x[2] for x in sample):
        return None
    positions = np.array([x[1] for x in sample])
    anchor = np.median(positions, axis=0)
    if np.max(np.linalg.norm(positions - anchor, axis=1)) > .10 * width:
        return None
    track.stop = anchor
    if track.moved:
        track.moved = False
        return "PARKING_CANDIDATE", anchor
    return None


def replay(rows, height=135, width=240):
    tracks = []
    events = []
    motion = np.zeros((height, width), np.uint32)
    timing = []
    for row in rows:
        begin = perf_counter()
        tick = int(row["frame"])
        boxes = [np.asarray(d["box"]) for d in row["direct"]]
        tracks = [t for t in tracks if tick - t.tick <= 2 and tick - t.started <= 64]
        costs = np.empty((len(tracks), len(boxes)))
        for i, track in enumerate(tracks):
            for j, box in enumerate(boxes):
                costs[i, j] = compare(track.box, box)
        matched = set()
        for i, j in zip(*linear_sum_assignment(costs)):
            if costs[i, j] >= 1:
                continue
            track, box = tracks[i], boxes[j]
            pt = contact(box)
            dist = np.linalg.norm(pt - contact(track.box))
            if tick == track.tick + 1 and 1.5 < dist < .45 * span(box) and not is_clipped(box):
                x, y = np.clip((pt / 2).astype(int), (0, 0), (width - 1, height - 1))
                motion[y, x] += 1
            event = step(track, tick, box)
            if event:
                kind, anchor = event
                events.append({"time_s": tick / 2, "type": kind,
                               "box_contact_px": pt.tolist(), "stop_px": anchor.tolist()})
            matched.add(j)
        for j in set(range(len(boxes))) - matched:
            box = boxes[j]
            tracks.append(Track(box, tick, started=tick))
        timing.append(1000 * (perf_counter() - begin))
    return events, motion, timing
