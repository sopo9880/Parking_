"""After both seals: point roles and identity transfer. No retuning or manual selection."""
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import cv2

from data import LAB, load, save, sha, require, canvas
from geometry import boxes_xyxy, bb, allowed, match, blob, polygon, overlaps, compare
from registry import locked, packets, open_packet, get_refs
from link import MODES, keysig, consecutive


def identifiers(items, eligible, pred_to_gt):
    ids = [a.get('car_id') for a in items]
    counts = Counter(ids)
    valid = {int(i):ids[i] for i in eligible
             if isinstance(ids[i],int) and ids[i]>0 and counts[ids[i]]==1}
    visible = {k:valid[v] for k,v in pred_to_gt.items() if v in valid}
    return set(valid.values()), visible, len(eligible)-len(valid)


def judge(left, right, pairs):
    a, p, _ = left
    b, q, _ = right
    opportunities = set(p.values()) & set(q.values())
    known = a & b
    require(opportunities <= known, 'invalid opportunity')
    aggregate = Counter(windows=1, truth=len(known), opportunities=len(opportunities))
    for method in MODES:
        links = pairs[method]
        require(len({a for a,b in links}) == len({b for a,b in links}) == len(links), 'not one-to-one')
        observed = [(p[u],q[v]) for u,v in links if u in p and v in q]
        correct = sum(x == y for x,y in observed)
        require(correct <= len(opportunities),'more links than targets')
        aggregate[method+'_proposed'] = len(links)
        aggregate[method+'_unknown'] = len(links)-len(observed)
        aggregate[method+'_right'] = correct
        aggregate[method+'_wrong'] = len(observed)-correct
    return aggregate


def point_type(point, target, zone, gt, cover):
    x,y = (int(a) for a in point)
    if zone:
        l,t,w,h = zone
        if not (l <= x < l+w and t <= y < t+h):
            return 'outside'
    require(0<=x<cover.shape[1] and 0<=y<cover.shape[0], 'bad point')
    candidate = gt[target]
    inside = (candidate.x<=x<candidate.r and candidate.y<=y<candidate.b
              and candidate.p[y-candidate.y, x-candidate.x] > 0)
    if inside:
        return 'both' if cover[y,x] > 1 else 'own'
    return 'other' if cover[y,x] else 'unmarked'


def diagnose(out, ref, shape, totals):
    from inference import prompts
    boxes = np.asarray(out['boxes']['Y'],float).reshape(-1,4)
    masks = np.empty((len(boxes),*shape),np.uint8)
    for i, row in enumerate(out['masks']['Y']):
        masks[i] = canvas(row, shape)
    ps, crops = prompts(boxes, masks)
    require(out['neg']==[i for i,p in enumerate(ps) if len(p)==4] and
            out['zoom']==sorted(i for items in crops.values() for i in items), 'changed trigger')
    del masks
    items, zone = ref['items'], ref['zone']
    truth = boxes_xyxy(items)
    pc, gc = [np.where(allowed(b, zone, False))[0] for b in (boxes, truth)]
    anchors = {int(pc[i]):int(gc[j]) for i,j in match(bb(boxes[pc], truth[gc]),.50).items()}
    gt = [polygon(a['segmentation'], shape) for a in items]
    cover = np.zeros(shape,np.uint16)
    for a in gt:
        cover[a.y:a.b,a.x:a.r] += a.p
    for index, target in anchors.items():
        y = gt[target]
        q = [blob(out['masks'][m][index], shape) for m in 'SFN']
        vals = overlaps(q,[y])[:,0]
        for kind, pos, u, v in [('positive',2,0,1),('negative',3,1,2)]:
            if len(ps[index]) <= pos:
                continue
            category = point_type(ps[index][pos],target,zone,gt,cover)
            totals[kind][category].update(compare({target:float(vals[u])},{target:float(vals[v])}))
    return identifiers(items, gc, anchors)


def run():
    cv2.setNumThreads(1)
    started = perf_counter()
    rows = locked()['public']
    k = keysig(rows)
    k['links'] = sha(LAB/'links-private.json')
    require(k == load(LAB/'links-seal.json'), 'link seal changed')
    links = load(LAB/'links-private.json')
    expected = [(j,i,t) for j,i,t in consecutive(rows) if t <= 30]
    require([(d['left'],d['right'],d['minutes']) for d in links] == expected, 'windows')
    refs = get_refs(rows)
    points = defaultdict(lambda: {z:defaultdict(Counter) for z in ('positive','negative')})
    targets = {}
    counts = Counter(invalid_annotations=0, no_annotation_window=0, excluded_long_gap=k['longer'])
    for i,j,r,p in packets(rows, 'public'):
        ref = refs.get((r['source'],r['key']))
        if not ref:
            continue
        out = open_packet(i,j,r,p)
        ids = diagnose(out,ref,r['size'][::-1],points[r['source']])
        if r['source']=='cnr':
            targets[i] = ids
            counts['invalid_annotations'] += ids[2]
        if (i+1)%250 == 0:
            print('point roles',i+1, 's',round(perf_counter()-started,1),flush=True)
    for d in links:
        if d['left'] not in targets or d['right'] not in targets:
            counts['no_annotation_window'] += 1
            continue
        counts.update(judge(targets[d['left']],targets[d['right']],d['pairs']))
    require(counts['windows']+counts['no_annotation_window']==k['n'], 'pair accounting')
    # Cross-check all point counts and threshold transitions against the main scoring pass.
    metrics = load(LAB/'metrics.json')
    for ds in points:
        for kind, key in [('positive','SF'),('negative','FN')]:
            total = Counter()
            for group in points[ds][kind].values():
                total.update(group)
            require(total == Counter(metrics['comparisons'][ds][key]),'different anchors or IoU changes')
    save(LAB/'diagnostics.json',dict(points=points, links=counts, metrics=sha(LAB/'metrics.json'),
                                    receipt=k, code=sha(__file__)),True)
    print('link transfer', dict(counts), 's',round(perf_counter()-started,1),flush=True)


if __name__ == '__main__':
    run()
