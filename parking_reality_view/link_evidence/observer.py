"""LE01 inference primitives. No annotation, calendar, site or stall input."""
from records import need, SEED
import cv2
import numpy as np
import torch
from torch import nn
from associate import rects, match, overlap

SIDE = 48
WIDTH = 1.25
ARMS = ('B', 'K', 'N', 'S', 'P')
LEARNED = ('P', 'S')


def init():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def queries(anchors, peers, taken=()):
    """Same set/order of admissible targets for each visual method."""
    if not len(anchors):
        return []
    covered = overlap(anchors, peers).max(1, initial=0.) >= .30
    adjacent = overlap(anchors, anchors) >= .50
    kept = []
    for i in range(len(anchors)):
        if i not in taken and not covered[i] and not adjacent[i, kept].any():
            kept.append(i)
    return kept


def request(a, b, z=None):
    links = match(overlap(b, a), .30)
    return {'old': queries(a, b, set(links.values())),
            'now': queries(b, a, links),
            'past': queries(z, np.vstack((a, b))) if z is not None else []}


def crop(image, box):
    h, w = image.shape[:2]
    l, t, r, b = box
    need(image.dtype == np.uint8 and image.shape[2] == 3 and 0 <= l < r <= w
         and 0 <= t < b <= h, 'invalid RGB crop')
    sx, sy = WIDTH*(r-l)/SIDE, WIDTH*(b-t)/SIDE
    trans = np.asarray([[sx, 0, (l+r-1-sx*(SIDE-1))/2],
                        [0, sy, (t+b-1-sy*(SIDE-1))/2]], np.float32)
    patch = cv2.warpAffine(image, trans, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


def patches(ref, target, proposals):
    need(ref.shape == target.shape, 'two images from a fixed view required')
    out = np.empty((len(proposals), 2, SIDE, SIDE, 3), np.uint8)
    for i, box in enumerate(proposals):
        out[i, 0], out[i, 1] = crop(ref, box), crop(target, box)
    return out


def local_correlation(batch):
    if not len(batch):
        return np.zeros(0)
    x = np.matmul(batch.astype(np.float32), np.array([.299, .587, .114], np.float32))
    x -= x.mean((2, 3), keepdims=True)
    x /= np.sqrt(np.square(x).sum((2, 3), keepdims=True)).clip(min=1e-5)
    return (.5 + .5*(x[:, 0]*x[:, 1]).sum((1, 2))).clip(0, 1)


def block(n, m, stride):
    return nn.Sequential(nn.Conv2d(n, m, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(m), nn.SiLU())


class Reader(nn.Module):
    """S gets only the query-side photo. P also gets the detected vehicle."""
    def __init__(self, arm):
        super().__init__()
        need(arm in LEARNED, 'model arm')
        self.arm = arm
        self.shared = nn.Sequential(block(3, 24, 2), block(24, 24, 1),
                                    block(24, 40, 2), block(40, 40, 1))
        self.compare = nn.Sequential(block(120, 64, 2), block(64, 64, 1), block(64, 96, 2),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 1))

    def forward(self, batch):
        u, v = batch[:, 0], batch[:, 1]
        if self.arm == 'S':
            u = v
        x = torch.cat((u, v)).permute(0, 3, 1, 2)
        a, b = self.shared(x).chunk(2)
        return self.compare(torch.cat((a, b, (a-b).abs()), 1)).flatten()


def normalized(raw):
    return raw.float().div(127.5).sub(1.)


@torch.inference_mode()
def evidence(batch, models):
    """Rows are N, S, P. No geometry or training labels reach the learned heads."""
    if not len(batch):
        return np.empty((0, 3))
    arr = [local_correlation(batch)]
    vals = normalized(torch.as_tensor(batch, device=next(models['P'].parameters()).device))
    for arm in ('S', 'P'):
        arr.append(models[arm](vals).sigmoid().cpu().numpy())
    matrix = np.column_stack(arr)
    need(np.isfinite(matrix).all() and (0 <= matrix).all() and (matrix <= 1).all(), 'bad scores')
    return matrix


def compare(old, now, z, a, b, earlier, models):
    """A historical claim is a separate query on z→a AND z→b, never pooled into pair scores."""
    wanted = request(a, b, earlier)
    left = patches(old, now, a[wanted['old']])
    right = patches(now, old, b[wanted['now']])
    older = wanted['past']
    pieces = [left, right]
    if older:
        pieces.extend([patches(z, old, earlier[older]), patches(z, now, earlier[older])])
    values = evidence(np.concatenate(pieces), models)
    u, v = len(left), len(left) + len(right)
    hist = np.minimum(values[v:v+len(older)], values[v+len(older):])
    return {key: [[idx, *vals] for idx, vals in zip(wanted[key], rows.tolist(), strict=True)]
            for key, rows in [('old', values[:u]), ('now', values[u:v]), ('past', hist)]}


def accept(rows, arm, cut):
    if arm == 'B':
        return set()
    if arm == 'K':
        return {r[0] for r in rows}
    j = ('-', 'N', 'S', 'P').index(arm)
    return {r[0] for r in rows if r[j] >= cut[arm]}
