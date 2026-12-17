"""Causal short paths and cross-view geometric witnesses, with no persistent ID."""
import numpy as np
from scipy.optimize import linear_sum_assignment

STILL = .0025
MOVE = .025
ALIGN = .0125


def xy(arr):
    x = np.asarray(arr, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Only finite 2D observations allowed")
    return x


def previous(a, b):
    """For each current point in b give its unambiguous index in a or -1."""
    a, b = xy(a), xy(b)
    idx = np.full(len(b), -1, dtype=int)
    if not a.size or not b.size:
        return idx
    d = np.hypot(*(a[:, None] - b).transpose(2, 0, 1))
    j = np.arange(len(b))
    i = d.argmin(0)
    best = d[i, j]
    ok = (best <= .10) & (d.argmin(1)[i] == j)
    cut = 1.25 * best + STILL
    if len(a) > 1:
        ok &= np.partition(d, 1, axis=0)[1] > cut
    if len(b) > 1:
        ok &= np.partition(d, 1, axis=1)[i, 1] > cut
    idx[ok] = i[ok]
    return idx


def trace(sequence, hz, ticks):
    """The first second after the split has no history outside the held part."""
    if hz <= 0 or not 0 <= ticks[0] <= ticks[-1] < len(sequence):
        raise ValueError("Outside time span")
    keys = set(ticks)
    history, result = [], []
    for t in range(ticks[0], ticks[-1]+1):
        p = xy(sequence[t])
        if t > ticks[0]:
            history.append(previous(sequence[t-1], p))
        if t not in keys:
            continue
        tags = np.full(len(p), "?")
        paths = []
        if t >= ticks[0] + hz:
            index = np.arange(len(p))
            points = np.zeros((hz+1, len(p), 2))
            points[0] = p
            for k in range(1, hz+1):
                active = index >= 0
                index[active] = history[-k][index[active]]
                known = index >= 0
                points[k, known] = sequence[t-k][index[known]]
                if (hz == 1 and k == 1) or (hz != 1 and k in (t-ticks[len(result)-1], hz)):
                    paths.append(index.copy())
            distance = np.linalg.norm(points-p, axis=2)
            length = np.linalg.norm(np.diff(points, axis=0), axis=2).sum(0)
            tags[(index >= 0) & (distance.max(0) <= STILL)] = "S"
            tags[(index >= 0) & (distance[-1] >= MOVE) & (distance[-1] >= .75*length)] = "M"
        result.append(("".join(tags.tolist()), paths))
    return result


def project(p, h):
    q = p @ h[:2, :2].T + h[:2, 2]
    r = p @ h[2, :2] + h[2, 2]
    return np.divide(q, r[:, None], out=np.full_like(q, 1e4), where=abs(r[:, None]) > 1e-9)


def align(p, q, homography):
    """Rebuild prior C with exactly the prior objective, returning its errors too."""
    if not len(p) or not len(q) or homography is None:
        return {}
    h = np.asarray(homography)
    a, b = project(p, h), project(q, np.linalg.inv(h))
    cost = np.maximum(np.linalg.norm(a[:, None]-q, axis=2),
                      np.linalg.norm(p[:, None]-b, axis=2))
    gain = np.maximum(0., 1 - (cost / MOVE)**2)
    if not np.any(gain > 0):
        return {}
    r, c = linear_sum_assignment(-gain)
    return {(int(i), int(j)): cost[i, j] for i, j in zip(r, c) if gain[i, j] > 0}


def witness(geometry, left, right, t, shift=0):
    """For an endpoint pair, both past indices have to point to the same pair.
    Offsets are in 2 Hz samples; no extrapolation around the split or a gap.
    """
    stable, moving = [], []
    if t < shift+2:
        return stable, moving
    marks, lags = left[t]
    other, steps = right[t-shift]
    if not lags or not steps:
        return stable, moving
    assert len(lags) == len(steps) == 2
    for (i, j), err in geometry[t].items():
        far = err
        for k in range(2):
            a, b = lags[k][i], steps[k][j]
            old = geometry[t-k-1].get((a, b))
            if old is None:
                break
            far = max(far, old)
        else:
            stable.append((i, j))
            if marks[i] == other[j] == "M" and far <= ALIGN:
                moving.append((i, j))
    return stable, moving
