"""VR01 causal visibility rescue; a box is an observation, not a car identity."""
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evidence_bridge"))
from causal import Channel, boxes, iou

ARMS = ("S", "U", "M", "A+", "I+", "J", "T", "G")
STATIC = ("S", "A+", "I+", "J")


def match(a, b, minimum=.50):
    """One-to-one: prefer the largest possible number of matches, then their IoU."""
    sc = iou(a, b)
    gain = np.where(sc >= minimum, min(sc.shape) + 1 + sc, 0.)
    l, r = linear_sum_assignment(gain, maximize=True)
    valid = gain[l, r] > 0
    return l[valid], r[valid]


def pairs(a, b):
    l, r = match(a, b)
    out = a[l].copy()
    out[:, :4] = (out[:, :4] + b[r, :4]) * .5
    out[:, 4] = np.minimum(a[l, 4], b[r, 4])
    return out


def conflict(a, b):
    """Guard against nested boxes, not just aligned ones."""
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    area = lambda rows: (rows[:, 2:4] - rows[:, :2]).prod(axis=1)
    covered = np.maximum(0, hi - lo).prod(axis=2)
    return (iou(a, b) >= .30) | (covered >= .70 * np.minimum(area(a)[:, None], area(b)[None, :]))


def add(base, extras):
    pending = extras[~conflict(extras, base).any(axis=1)]
    if not len(pending):
        return base.copy()
    order = np.argsort(-pending[:, 4], kind="stable")
    collides = conflict(pending, pending)
    keep = []
    for j in order:
        if not collides[j, keep].any():
            keep.append(j)
    return np.vstack([base, pending[keep]])


def static(raw, a, i):
    s, a, i = map(boxes, (raw, a, i))
    return {"S": s, "A+": add(s, a), "I+": add(s, i), "J": add(s, pairs(a, i))}


def supported(current, reference, threshold):
    return (iou(current, reference) >= threshold).any(axis=1)


class View:
    def __init__(self):
        self.baseline = Channel()
        self.recent = deque(maxlen=3)

    def push(self, ts, raw, u, a, i, record=True):
        s, u, a, i = map(boxes, (raw, u, a, i))
        eb = self.baseline.push(ts, s, record=record)
        p = pairs(a, i)
        j = add(u, p)
        curr = np.vstack([a, i])
        stable = np.zeros(len(curr), int)
        for _, old in self.recent:
            stable += supported(curr, old, .50)
        t = add(j, curr[stable >= 2])
        keep = np.ones(len(u), bool)
        if len(self.recent) >= 2:
            evidence = np.vstack([curr, self.recent[-1][0], self.recent[-2][0]])
            keep = (u[:, 4] >= .50) | supported(u, evidence, .30)
        g = np.vstack([u[keep], t[len(u):]])
        if record:
            self.recent.append((s.copy(), p.copy()))
        return {"S": s, "U": u, "M": eb["M"], "A+": add(u, a), "I+": add(u, i),
                "J": j, "T": t, "G": g}


class ThreeCameras:
    """Use a common monitor time, not invented inter-camera identities or a facility total."""
    def __init__(self):
        self.views = [View() for _ in range(3)]

    def push(self, ts, detections, record=True):
        if len(detections) != 3 or any(len(row) != 4 for row in detections):
            raise ValueError("Expected three simultaneous (S,U,A,I) arrays")
        obs = [tuple(map(boxes, d)) for d in detections]
        panels = [v.push(ts, *d, record=record) for v, d in zip(self.views, obs, strict=True)]
        return dict(panels=panels, counts=[len(v["T"]) for v in panels],
                    added=[len(v["T"]) - len(v["U"]) for v in panels],
                    unique_cars=None, facility_count=None, world_coordinates=None)
