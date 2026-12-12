"""Anonymous spatial coactivity maps. The prediction interface accepts source data only."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os

import cv2 as cv
import numpy as np

ROOT = Path(os.environ.get("OVERLAP_OUT", Path(os.getenv("LOCALAPPDATA", ".")) / "ParkingTemporalOverlap"))
PUBLIC = ROOT / "public"
CAMERAS = ("top_left", "bottom_left", "bottom_right")
ROWS, COLS = 10, 18
N = ROWS * COLS
ACTIVE = .0008
SEED = 12407
cv.setNumThreads(2)


def checksum(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(name, record, folder=ROOT):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False,
                              default=lambda v: v.tolist()), encoding="utf8")
    os.replace(tmp, path)


def normalize(a):
    return a / np.maximum(a.sum(-1, keepdims=True), 1.e-12)


def top(prob, size=N // 10):
    # Seeded tie order independent of camera, field results and evaluation times.
    shuffled = np.random.default_rng(SEED).permutation(N)
    idx = shuffled[np.argsort(-prob[..., shuffled], axis=-1, kind="stable")[..., :size]]
    mask = np.zeros_like(prob)
    np.put_along_axis(mask, idx, 1, -1)
    return mask


def grid_change(a, b, box_mask=None):
    delta = b.astype(np.float32) - a
    response = np.clip(abs(delta - cv.blur(delta, (9, 9))) - 7, 0, 32) / 32

    def pool(image):
        return cv.resize(image, (COLS, ROWS), interpolation=cv.INTER_AREA).reshape(-1)

    raw = pool(response)
    if box_mask is None:
        return raw
    return raw, pool(response * box_mask)


def mass_maps(maps, cutoff=ACTIVE):
    amount = maps.mean(-1)
    return normalize(maps) * (amount >= cutoff)[..., None], amount


@dataclass
class Transfer:
    prior: np.ndarray
    quantiles: np.ndarray
    global_priors: np.ndarray
    matrix: np.ndarray
    training_pairs: int

    @classmethod
    def fit(cls, source, target, strength):
        valid = (source.sum(1) > 0) & (target.sum(1) > 0)
        a, b = source[valid].astype(float), target[valid].astype(float)
        if not len(a):
            return None
        p = b.mean(0)
        cuts = np.quantile(strength[valid], [1/3, 2/3])
        group = np.searchsorted(cuts, strength[valid])
        by_level = np.stack([b[group == i].mean(0) if (group == i).any() else p for i in range(3)])
        matrix = normalize(a.T @ b + p)
        return cls(p, cuts, by_level, matrix, len(a))

    def predict(self, source, strength):
        return dict(prior=np.broadcast_to(self.prior, source.shape),
                    global_only=self.global_priors[np.searchsorted(self.quantiles, strength)],
                    transfer=source @ self.matrix)


def intervals(delta, block, seed=SEED):
    # Effect is weighted by the number of observations, not the number of blocks.
    _, group, n = np.unique(block, return_inverse=True, return_counts=True)
    d = np.bincount(group, weights=delta)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(20):
        signs = 2*rng.integers(0, 2, (1000, len(d))) - 1
        extreme += int((signs @ d >= d.sum() - 1.e-10).sum())
    # Keep the predeclared 19999 draws.
    extreme -= int(signs[-1] @ d >= d.sum() - 1.e-10)
    draws = rng.integers(0, len(d), size=(5000, len(d)))
    ci = np.quantile(d[draws].sum(1)/n[draws].sum(1), [.025, .975])
    loo = (d.sum()-d)/(len(delta)-n) if len(d)>1 else np.array([0.])
    return dict(blocks=len(n), lower=ci[0], upper=ci[1],
                min_leave_one_block=loo.min(), p=(1+extreme)/20000)


def evaluate(predictions, source, target, block):
    active_a = source.sum(1)>0
    active_b = target.sum(1)>0
    use = active_a & active_b
    stats = dict(frames=len(target), source=int(active_a.sum()), target=int(active_b.sum()),
                 both=int(use.sum()), p=1., blocks=0)
    if predictions is None or not use.any():
        return stats
    y = target[use]
    masks = {k:top(v[use]) for k,v in predictions.items()}
    values = {k:(v*y).sum(1) for k,v in masks.items()}
    stats.update({k:v.mean() for k,v in values.items()})
    gain = values["transfer"] - values["global_only"]
    stats.update(intervals(gain, block[use]))
    stats.update(over_global=gain.mean(), over_prior=stats['transfer']-stats['prior'])
    # Circular rotation only among simultaneously active frames within a short block.
    # Both the real and sham scores use exactly the same rows.
    differences = []
    for b in np.unique(block[use]):
        ix = np.flatnonzero(block[use]==b)
        if len(ix)>=4:
            wrong = np.roll(y[ix], len(ix)//2, axis=0)
            differences.extend(((y[ix]-wrong)*masks['transfer'][ix]).sum(1))
    stats.update(temporal_n=len(differences),
                 over_rotated=np.mean(differences) if differences else None)
    return stats


def holm(records):
    last = 0.
    for i,r in enumerate(sorted(records, key=lambda x:x['p'])):
        last = max(last, min(1., r['p']*(len(records)-i)))
        r['p_holm'] = last
        conditions = dict(support=r['both']>=40 and r['blocks']>=5,
                          corrected=last<=.05,
                          gains=min(r.get('over_prior',-1),r.get('over_global',-1))>=.05,
                          timing=r.get('over_rotated') is not None and r['over_rotated']>=.02,
                          robust=r.get('min_leave_one_block',-1)>0.)
        r['checks'] = conditions
        r['pass_direction'] = all(conditions.values())

