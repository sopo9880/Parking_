"""OP01: detection-only proposals; intervention and arbitration never see a label."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "consensus_memory"))
from memory import np, boxes, match, iou, parent_mask, conflict

ARMS = ("U", "B", "H", "All", "Z", "M", "In", "Out", "P", "Replace")
VIEWS = ("crop", "mirror", "erase", "corner")


def owner(base, q):
    if not parent_mask(q[None], base)[0]:
        return None
    candidates = [k for k in range(len(base)) if parent_mask(q[None], base[k:k+1])[0]]
    return max(candidates, key=lambda k: iou(q[None], base[k:k+1])[0, 0])


def candidates(base, small, low, joint, single):
    """Advertise a location just once. Keep CM01's H in its original order."""
    items, seen = [], []
    for tag, data in zip("HLJA", (small, low, joint, single), strict=True):
        for q in boxes(data):
            if tag != "H" and conflict(q[None], boxes(seen)).any():
                continue
            k = owner(base, q) if tag in "HL" else None
            if tag == "H":
                assert k is not None
            if tag == "L" and k is None:
                continue
            if tag in "JA" and conflict(q[None], base).any():
                continue
            items.append(dict(tag=tag, q=q, owner=k))
            seen.append(q)
    return items


def overlap(rect, others):
    lo = np.maximum(rect[:2], others[:, :2])
    hi = np.minimum(rect[2:4], others[:, 2:4])
    return np.maximum(0., hi-lo).prod(axis=1)


def square(wh, base, item):
    q, k = item["q"], item["owner"]
    pair = q[None] if k is None else np.stack([q, base[k]])
    a, b = pair[:, :2].min(axis=0), pair[:, 2:4].max(axis=0)
    mid, d = (a+b)/2, max(48, 1.2 * (b-a).max())
    return np.r_[np.maximum(np.floor(mid-d), 0), np.minimum(np.ceil(mid+d), wh)].astype(int)


def regions(wh, base, item):
    q = item["q"]
    outer = square(wh, base, item)
    left, top, right, bottom = outer
    assert np.all(q[:2] >= outer[:2] - .01) and np.all(q[2:4] <= outer[2:] + .01)
    center = (q[:2] + q[2:4])/2
    radius = .4*(q[2:4]-q[:2])
    erase = np.r_[np.floor(center-radius), np.ceil(center+radius)].astype(int)
    erase[:2] = np.maximum(erase[:2], outer[:2])
    erase[2:] = np.minimum(erase[2:], outer[2:])
    w, h = erase[2:] - erase[:2]
    assert w > 0 and h > 0
    pool = [np.asarray([x, y, x+w, y+h]) for y in (top, bottom-h) for x in (left, right-w)]
    safe = [r for r in pool if not overlap(r, q[None])[0]]
    corner = min(safe, key=lambda r: overlap(r, base).sum()) if safe else None
    return outer, erase, corner


def intervention(image, base, item):
    rect, target, corner = regions(image.shape[1::-1], base, item)
    l, t, r, b = rect
    crop = image[t:b, l:r].copy()
    color = np.rint(crop.mean(axis=(0, 1))).astype(np.uint8)

    def hide(zone):
        result = crop.copy()
        if zone is not None:
            x1, y1, x2, y2 = zone - [l, t, l, t]
            result[y1:y2, x1:x2] = color
        return result

    return [crop, crop[:, ::-1].copy(), hide(target), hide(corner)], rect, corner is not None


def project(raw, rect, flip):
    obs = boxes([r for r in raw if r[2] > r[0] and r[3] > r[1]])
    if flip:
        obs[:, [0, 2]] = (rect[2]-rect[0]) - obs[:, [2, 0]]
    obs[:, :4] += np.tile(rect[:2], 2)
    return obs


def decision(base, item, views, control_ok):
    """A second, unassigned detection is compulsory; the parent's own hit never votes twice."""
    q, k = item["q"], item["owner"]
    score, present, separate, direct = [], [], [], []
    for raw in views:
        r = boxes(raw)
        taken, reserved = match(base, r)
        fresh = np.delete(r, reserved, axis=0)
        residual = fresh[iou(q[None], fresh)[0] >= .50]
        valid_parent = k is None or k in taken
        s = float(residual[:, 4].max()) if len(residual) else 0.
        score.append(s)
        present.append(bool(valid_parent))
        separate.append(bool(valid_parent and s > 0))
        direct.append(bool((iou(q[None], r) >= .50).any()))
    z = separate[0]
    mirror = z and separate[1]
    control = mirror and separate[3] and control_ok
    drop = min(score[0], score[3]) - score[2]
    return dict(Z=z, M=mirror, control=control, P=control and present[2] and drop >= .15,
                clear_owner=present[0], clear_any=direct[0], clear_residual=score[0] > 0,
                erase_owner=present[2], drop=round(drop, 8))


def compose(rec):
    base, mods = boxes(rec["base"]), rec["offers"]
    result = dict(U=boxes(rec["u"]), B=base)
    for arm in ("H", "All", "Z", "M", "In", "Out", "P"):
        def use(v):
            if arm == "All":
                return True
            if arm == "H":
                return v["tag"] == "H"
            if arm in ("In", "Out"):
                return v["vote"]["P"] and (v["owner"] is not None) == (arm == "In")
            return v["vote"][arm]
        result[arm] = np.vstack((base, boxes([v["q"] for v in mods if use(v)])))
    changed, replace = set(), base.copy()
    for v in mods:
        j = v["owner"]
        if j is not None and j not in changed:
            replace[j] = v["q"]
            changed.add(j)
    result["Replace"] = replace
    assert tuple(result) == ARMS
    assert len(result["In"]) + len(result["Out"]) == len(result["P"]) + len(base)
    return result
