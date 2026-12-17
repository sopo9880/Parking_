"""View-invariant *time of local change*, not appearance matching between cameras."""
import numpy as np


def intensity(pixels):
    img = np.asarray(pixels)
    if img.ndim != 2 or not img.size:
        raise ValueError("Grayscale image expected")
    q10, mid, q90 = np.percentile(img[::4, ::4], [10, 50, 90])
    return (img.astype(np.float32) - np.float32(mid)) / np.float32(max(float(q90-q10), .05*255))


def centered(x):
    """Remove common-mode change and limit rare peaks before unit normalization."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Nonnegative finite differences required")
    y = np.maximum(x - np.median(x, axis=1, keepdims=True), 0)
    # A 98th percentile of zero means an extremely sparse trace: do not inflate it.
    cap = np.quantile(y, .98, axis=0)
    y = np.minimum(y, cap)
    high = (y > 0) & (y >= np.quantile(y, .75, axis=0))
    y -= y.mean(axis=0)
    norms = np.linalg.norm(y, axis=0)
    signal = y / np.maximum(1.e-10, norms)
    return signal, high


def margins(matrix):
    """Both the row and column winner need an absolute advantage. No singleton wins."""
    if min(matrix.shape) < 2:
        return np.zeros_like(matrix, dtype=bool)
    row = np.partition(matrix, -2, axis=1)[:, -2]
    col = np.partition(matrix, -2, axis=0)[-2]
    return matrix >= np.maximum(row[:, None], col[None, :]) + .06


def support(x, y, blocks):
    if len(x) != len(y) or len(x) != len(blocks):
        raise ValueError("Misaligned trace")
    return len(np.unique(np.asarray(blocks)[x & y]))


def propose(windows):
    """windows: two non-overlapping time blocks of A and B change and group labels."""
    if len(windows) != 2:
        raise ValueError("Two independent windows required")
    if any(len(x) != len(y) or len(x) != len(b) for x, y, b in windows):
        raise ValueError("Shape mismatch")
    if min(len(x) for x, _, _ in windows) < 25:
        return [], dict(n=0, peak=None)
    both = tuple(np.concatenate(v, axis=0) for v in zip(*windows))
    values = []
    flags = []
    for a, b, t in [both, *windows]:
        l, u = centered(a)
        r, v = centered(b)
        values.append(l.T @ r)
        flags.append((u, v, t))
    s, early, late = values
    above = (s >= .50)
    repeated = above & (early >= .30) & (late >= .30)
    unique = repeated & margins(s)
    pairs = []
    for i, j in zip(*np.where(unique), strict=True):
        votes = [support(x[:, i], y[:, j], blocks) for x, y, blocks in flags[1:]]
        if min(votes) < 2:
            continue
        pairs.append(dict(i=int(i), j=int(j), s=float(s[i, j]),
                          halves=[float(early[i, j]), float(late[i, j])], blocks=votes))
    return pairs, dict(n=int(s.size), peak=float(s.max()), above=int(above.sum()),
                       repeated=int(repeated.sum()), unique=int(unique.sum()), kept=len(pairs))


def members(records):
    return {(r["i"], r["j"]) for r in records}
