"""PA01: observational persistence; no camera IDs, labels, slots, files or trained weights."""
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visibility_rescue"))
from fusion import boxes, conflict, iou, match  # noqa: E402

ARMS = ("R", "C", "G", "D", "T")


def gray(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("uint8 frames required")
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim != 2:
        raise ValueError("A single gray or BGR frame is required")
    return img


def compare(fr, to, region):
    """Never normalize away a flat patch. Compare the same image coordinates in both views."""
    if fr.shape != to.shape or fr.ndim != 2:
        raise ValueError("Fixed view only")
    x = np.array(region[:4], float)
    margin = .10 * (x[2:] - x[:2])
    l, t = np.maximum(0, np.floor(x[:2] + margin)).astype(int)
    r, b = np.minimum(fr.shape[::-1], np.ceil(x[2:] - margin)).astype(int)
    if min(r-l, b-t) < 6:
        return False
    a, z = (cv2.resize(im[t:b, l:r], (20, 20), interpolation=cv2.INTER_AREA).astype(float)
            for im in (fr, to))
    ma, mz = a.mean(), z.mean()
    if abs(ma - mz) > 25:
        return False
    a, z = a-ma, z-mz
    sa, sz = np.sqrt((a*a).mean()), np.sqrt((z*z).mean())
    if min(sa, sz) < 6:
        return False
    diff = np.abs(a-z)
    return bool((a*z).mean() >= .88 * sa * sz and diff.mean() <= 11
                and diff.reshape(2, 10, 2, 10).mean(axis=(1, 3)).max() <= 18)


def temporal(add, veto, region, witnesses):
    """Conflict guard applies even if a present detection is deferred."""
    q = region[None]
    if conflict(q, witnesses).any() or (add and conflict(q, boxes(add)).any()):
        return
    if not veto:
        add.append(region)


class Panel:
    def __init__(self):
        self.recent = deque(maxlen=3)
        self.last = None

    def push(self, t, image, detections, record=True):
        if not np.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError("Observation order violation")
        image, now = gray(image), boxes(detections)
        if self.recent and self.recent[-1][0].shape != image.shape:
            raise ValueError("Start a fresh Panel for a changed view")
        prev = list(reversed(self.recent))
        seen, seen_px = np.ones(len(now), bool), np.ones(len(now), bool)
        if len(prev) >= 2:
            novel = (now[:, 4] < .55)
            for _, earlier in prev[:2]:
                novel &= ~(iou(now, earlier) >= .35).any(axis=1)
            seen[novel] = False
            for j in np.where(novel)[0]:
                seen_px[j] = not all(compare(fr, image, now[j]) for fr, _ in prev[:2])

        plain, gated, audit = [], [], []
        # Age is one for the most recent observation. An older anchor must also have
        # been missing on the intervening step; do not resurrect superseded boxes.
        for i in range(len(prev)-1):
            ref_im, cur = prev[i]
            idx, _ = match(cur, prev[i+1][1], .55)
            keep = np.ones(len(cur), bool)
            for _, new in prev[:i]:
                keep &= ~conflict(cur, new).any(axis=1)
            for j in idx:
                if not keep[j] or conflict(cur[j:j+1], now).any():
                    continue
                q = cur[j]
                ok = compare(ref_im, image, q) and all(compare(ref_im, fr, q) for fr, _ in prev[:i])
                temporal(plain, False, q, now)
                temporal(gated, not ok, q, now)
                audit.append([i+1, int(j), ok])

        out = dict(R=now, C=np.vstack((now, boxes(plain))), G=np.vstack((now, boxes(gated))),
                   D=np.vstack((now[seen], boxes(plain))), T=np.vstack((now[seen_px], boxes(gated))))
        trace = dict(candidates=audit, held=len(gated), deferred=np.flatnonzero(~seen_px).tolist(),
                     delayed=np.flatnonzero(~seen).tolist())
        if record:
            self.last = t
            self.recent.append((image.copy(), now.copy()))
        return out, trace
