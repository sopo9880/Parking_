"""One independent causal channel for each image plane; the outputs never feed it."""
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment


def boxes(rows):
    a = np.array(rows, float).reshape(-1, 6)
    if (not np.isfinite(a).all() or np.any(a[:, 2:4] <= a[:, :2]) or
            np.any(a[:, 4] < 0) or np.any(a[:, 4] > 1)):
        raise ValueError("Malformed xyxy-score-class observation")
    return a


def iou(x, y):
    x, y = x[:, None, :4], y[None, :, :4]
    area = lambda arr: (arr[..., 2:4] - arr[..., :2]).prod(axis=-1)
    lo, hi = np.maximum(x[..., :2], y[..., :2]), np.minimum(x[..., 2:], y[..., 2:])
    inter = np.maximum(0., hi - lo).prod(axis=-1)
    return inter / np.maximum(1.e-10, area(x) + area(y) - inter)


def paired(x, y, minimum):
    """First maximize cardinality, then overlap. Return masks, never vehicle IDs."""
    scores = iou(x, y)
    links = np.where(scores >= minimum, min(scores.shape) + 1 + scores, 0.)
    rows, cols = linear_sum_assignment(links, maximize=True)
    mask = np.zeros(len(x), bool)
    mask[rows[links[rows, cols] > 0]] = True
    return mask


class Channel:
    def __init__(self):
        self.history = deque(maxlen=3)
        self.last = None

    def push(self, ts, raw, record=True):
        if not np.isfinite(ts) or (self.last is not None and ts <= self.last):
            raise ValueError("Strictly increasing stream required")
        self.last = ts
        x = boxes(raw)
        history = [a for _, a in self.history]
        keep = np.ones(len(x), dtype=bool)
        cached = np.empty((0, 6))
        if len(history) >= 2:
            keep = (x[:, 4] >= .50) | paired(x, history[-1], .30) | paired(x, history[-2], .30)
        if len(history) == 3:
            a, b, prev = history
            stable = paired(prev, a, .65) & paired(prev, b, .65)
            # Never consume a current detection twice or fill from a synthetic output.
            free = ~(iou(prev, x) >= .30).any(axis=1)
            cached = prev[stable & free]
        if record:
            self.history.append((ts, x.copy()))
        return dict(S=x, D=x[keep], H=np.vstack([x, cached]), M=np.vstack([x[keep], cached]),
                    held=len(cached), dropped=int((~keep).sum()))


class ThreePanels:
    """Streaming interface. Separation of raw, held, and unobservable is intentional."""
    def __init__(self):
        self.views = [Channel() for _ in range(3)]

    def push(self, ts, raw, record=True):
        if len(raw) != 3:
            raise ValueError("Do not insert or lose a viewpoint")
        # Validate all three inputs before advancing the channels.
        panels = [boxes(x) for x in raw]
        decisions = [q.push(ts, x, record) for q, x in zip(self.views, panels, strict=True)]
        return dict(observations=decisions, visible_panel_counts=[len(z["M"]) for z in decisions],
                    unique_vehicles=None, facility_total=None, ground_positions=None)
