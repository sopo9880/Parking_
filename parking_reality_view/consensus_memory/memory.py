"""CM01 candidate: per-panel, fixed-view, bounded consensus. No file or label inputs."""
from collections import deque
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visibility_rescue"))
from companion import companion, residual
from fusion import add, boxes, conflict, iou, match

ARMS = ("U", "N", "Q", "F", "D", "H")


def hits(ref, obs, threshold):
    out = np.zeros(len(ref), bool)
    if len(obs) and len(ref):
        out[match(ref, obs, threshold)[0]] = True
    return out


def parent_mask(ref, base):
    """At least one enclosing witness, and no similarly sized current duplicate."""
    if not len(ref) or not len(base):
        return np.zeros(len(ref), bool)
    area = lambda a: (a[:, 2:4] - a[:, :2]).prod(axis=1)
    scale = area(ref)[:, None] / area(base)
    sc = iou(ref, base)
    lo = np.maximum(ref[:, None, :2], base[None, :, :2])
    hi = np.minimum(ref[:, None, 2:4], base[None, :, 2:4])
    inside = np.maximum(0., hi - lo).prod(axis=2) / area(ref)[:, None]
    enclosing = ((scale <= .60) & (inside >= .70) & (sc >= .10)).any(axis=1)
    duplicate = ((scale > .60) & (sc >= .30)).any(axis=1)
    return enclosing & ~duplicate


class Track:
    """Proposals change geometry only on fresh N evidence, not on carried estimates."""
    def __init__(self, t, obs):
        self.log = deque(maxlen=21)
        self.active = False
        self.update(t, obs)

    def update(self, t, obs):
        self.log.append((t, obs.copy()))
        self.last = self.support = t
        self.ref = obs.copy()
        self.ref[:4] = np.median([x[:4] for _, x in list(self.log)[-4:]], axis=0)
        if sum(t - h <= 20 for h, _ in self.log) >= 4:
            self.active = True

    def valid(self, t):
        if t - self.support > 8 or t - self.last > 40:
            self.active = False
        return self.active or t - self.last <= 20


def flicker(u, a, i, ra, ri, history):
    """Prior six raw U observations only. Never reuse held or synthesized outputs."""
    keep = np.ones(len(u), bool)
    if len(history) >= 2:
        keep = (u[:, 4] >= .40)
        for x in (a, i, history[-1], history[-2]):
            keep |= hits(u, x, .30)
    base = u[keep]
    if len(history) == 6:
        prev = history[-1]
        free = prev[~conflict(prev, u).any(axis=1)]
        if len(free):
            support = hits(free, ra, .45) | hits(free, ri, .45)
            stable = sum(hits(free, old, .60).astype(int) for old in history)
            base = add(base, free[support & (stable >= 5)])
    return base, int((~keep).sum()), len(base) - int(keep.sum())


class Panel:
    def __init__(self):
        self.history = deque(maxlen=6)
        self.tracks = []
        self.clock = None

    def push(self, t, u, a, i, record=True):
        """One unit is one scheduled observation. Off-grid probes never alter history."""
        if not np.isfinite(t) or (self.clock is not None and t <= self.clock):
            raise ValueError("Time must increase")
        if not record:
            return deepcopy(self).push(t, u, a, i)
        u, a, i = map(boxes, (u, a, i))
        if self.clock is not None and t - self.clock > 1.000001:
            self.tracks.clear()
            self.history.clear()
        self.clock = t
        n = companion(u, a, i)
        ra, ri = residual(u, a), residual(u, i)
        d, removed, filled = flicker(u, a, i, ra, ri, self.history)
        self.history.append(u.copy())

        tracks = self.tracks = [tr for tr in self.tracks if tr.valid(t)]
        if len(n):
            refs = boxes([tr.ref for tr in tracks])
            l, r = match(refs, n, .55)
            for j, k in zip(l, r, strict=True):
                tracks[j].update(t, n[k])
            for k in sorted(set(range(len(n))) - set(r)):
                tracks.append(Track(t, n[k]))
        refs = boxes([tr.ref for tr in tracks])
        fresh = np.array([tr.last == t for tr in tracks], bool)
        support = hits(refs, ra, .45) | hits(refs, ri, .45)
        for j in np.flatnonzero(support):
            tracks[j].support = t
        allow = parent_mask(refs, u) & np.array([tr.active for tr in tracks], bool)
        # Prefer a current pair, then a current witness, then the briefly retained estimate.
        kinds = np.where(fresh, 0, np.where(support, 1, 2))
        selected = []
        if allow.any():
            collides = conflict(refs, refs)
            for k in sorted(np.flatnonzero(allow), key=lambda j: (kinds[j], -refs[j, 4], j)):
                if not collides[k, selected].any():
                    selected.append(k)
        q, category = refs[selected], kinds[selected]
        both = parent_mask(q, d)
        arms = dict(U=u, N=np.vstack([u, n]), Q=np.vstack([u, q]),
                    F=np.vstack([u, q[category < 2]]), D=d, H=np.vstack([d, q[both]]))
        flags = dict(drop=removed, fill=filled, raw=len(n),
                     q=np.bincount(category, minlength=3), h=np.bincount(category[both], minlength=3))
        return arms, flags
