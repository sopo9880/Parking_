"""Train at previously detected locations, without carrying any IDs into prediction."""
from collections import Counter
import io
from time import perf_counter

from records import (LAB, SEED, code, pairlist, labels, boxes, sha, sig, need, read, save,
                     fixed, save_bytes)
from common import image, environment
from observer import Reader, LEARNED, SIDE, request, patches, init, normalized, rects, overlap
from diagnosis import endpoint
import torch
import numpy as np
from torch.nn import functional as F

RECIPE = ('records.py', 'prepare.py', 'diagnosis.py', 'PROTOCOL_ko.md', 'observer.py', 'learner.py')
EPOCHS = 10
BATCH = 256
STEPS = 192


def sample_labels(points, ref, other):
    # Only the training split may construct these targets.
    tags = [ref['reverse'].get(i) for i in ref['pred']]
    mat = overlap(points[ref['pred']], other['boxes'])
    lookup = other['index']
    return [int(k in lookup and mat[i, lookup[k]] >= .50) for i, k in enumerate(tags)]


def training_set():
    predictions = boxes('train')
    ref = labels('train')
    pairs = pairlist('train')
    capacity = sum(len(a) + len(b) for a, b in predictions)
    need(torch.cuda.mem_get_info()[0] > capacity*SIDE*SIDE*6+(1800 << 20), 'not enough GPU memory')
    data = torch.empty((capacity, 2, SIDE, SIDE, 3), dtype=torch.uint8, device='cuda')
    info = Counter()
    y, q = [], []
    import hashlib
    proof = hashlib.sha256()
    for (x, z), (old, now) in zip(pairs, predictions, strict=True):
        a, b = rects(old), rects(now)
        gt, other = [endpoint(p, ref[str(r['uid'])]) for p, r in ((a, x), (b, z))]
        if not (gt['valid'] and other['valid']):
            info['skipped'] += 1
            continue
        info['pairs'] += 1
        ims = [image(t)[1] for t in (x, z)]
        query = request(a, b)
        for j, key, boxes0, src, dst in [(0, 'old', a, gt, other), (1, 'now', b, other, gt)]:
            values = sample_labels(boxes0, src, dst)
            raw = patches(ims[j], ims[1-j], boxes0[src['pred']])
            proof.update(raw)
            data[len(y):len(y)+len(raw)].copy_(torch.from_numpy(raw))
            y.extend(values)
            q.extend(int(i in query[key]) for i in src['pred'])
    y = np.array(y, np.float32)
    q = np.array(q, bool)
    info.update(positive=int(y.sum()), n=len(y), questions=int(q.sum()), positive_questions=int(y[q].sum()))
    weight = np.where(q, 4., 1.)
    for k in [0, 1]:
        weight[y == k] /= weight[y == k].sum()
    print('training patches', info, flush=True)
    return data[:len(y)], torch.tensor(y, device='cuda'), weight / weight.sum(), dict(
        counts=info, patches=proof.hexdigest(), targets=sig(y), queries=sig(q),
        truth=sha(LAB / 'train-reference-private.json'), source=sha(LAB / 'base-train.json'))


def augment(raw, random):
    x = normalized(raw)
    n = len(raw)
    coin = torch.rand((n, 1, 1, 1, 1), generator=random, device='cuda') > .50
    x = torch.where(coin, x.flip(3), x)
    # Different exposures, same geometry.
    params = torch.rand((2, n, 2, 1, 1, 1), generator=random, device='cuda') * 2 - 1
    return (x * (1 + .14 * params[0]) + .10 * params[1]).clamp(-1., 1.)


def persist(net, arm, note):
    raw = io.BytesIO()
    torch.save(net.state_dict(), raw)
    weight = save_bytes(LAB / (arm + '.pt'), raw.getvalue())
    save('fit-' + arm + '.json', dict(arm=arm, weights=weight, **note))


def train(arm, bank, target, weight, inputs, env):
    init()
    net = Reader(arm).cuda().to(memory_format=torch.channels_last)
    rng = np.random.default_rng(SEED)
    aug_rng = torch.Generator(device='cuda').manual_seed(SEED)
    optim = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS*STEPS, eta_min=.00010)
    losses = []
    trace = []
    start = perf_counter()
    for epoch in range(EPOCHS):
        samples = rng.choice(len(weight), (STEPS, BATCH), p=weight)
        trace.append(sig(samples))
        indices = torch.as_tensor(samples, device='cuda')
        running = torch.zeros((), device='cuda')
        for index in indices:
            x = augment(bank[index], aug_rng)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(net(x), target[index])
            loss.backward()
            optim.step()
            sched.step()
            running.add_(loss.detach())
        value = float((running / STEPS).item())
        need(np.isfinite(value), 'nonfinite loss')
        print(arm, epoch+1, round(value, 5), 'elapsed', round(perf_counter()-start, 1), flush=True)
        losses.append(value)
    note = dict(code=code(*RECIPE), training=inputs, env=env, epochs=EPOCHS, steps=STEPS,
                batch=BATCH, seed=SEED, sampled=trace, loss=losses, parameters=sum(p.numel() for p in net.parameters()))
    persist(net, arm, note)


def load(arm, device='cuda'):
    meta = read(LAB / ('fit-' + arm + '.json'))
    need(meta['arm'] == arm and meta['code'] == code(*RECIPE) and meta['epochs'] == EPOCHS,
         'frozen fit mismatch')
    net = Reader(arm)
    net.load_state_dict(torch.load(fixed(LAB / (arm + '.pt'), meta['weights']),
                                   weights_only=True, map_location='cpu'), strict=True)
    return net.to(device).eval()


if __name__ == '__main__':
    init()
    frozen = code(*RECIPE)
    env = environment()
    data = training_set()
    for method in LEARNED:
        if not (LAB / ('fit-' + method + '.json')).exists():
            train(method, *data, env)
        load(method)
        need(code(*RECIPE) == frozen, 'training recipe changed')
    print('finished both models')
