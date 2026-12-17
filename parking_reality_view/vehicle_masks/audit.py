"""Independent COCO-RLE & maximum-cardinality replay. Never loads a trained model."""
import base64
import itertools
from collections import Counter
from time import perf_counter
import zlib

import numpy as np
from pycocotools import mask as coco
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from data import LAB, load, save, sha, require, ARMS
from registry import locked, packets, open_packet, get_refs


def encode(raw, height, width):
    """Row-packed local bits -> global column-major foreground runs.

    No bounding-box intersection code or patch decoder from the first scorer is used.
    """
    x, y, w, h, payload = raw
    require(0 <= x <= x+w <= width and 0 <= y <= y+h <= height, 'outside canvas')
    if not w:
        require(raw == [0, 0, 0, 0, ''], 'corrupt zero')
        counts = [height*width]
    else:
        packed = zlib.decompress(base64.b64decode(payload, validate=True))
        bits = np.unpackbits(np.frombuffer(packed, np.uint8))
        require(len(packed) == (w*h+7)//8 and not bits[w*h:].any(), 'padding')
        m = bits[:h*w].reshape(h, w)
        require(m[:, 0].any() and m[:, -1].any() and m[0].any() and m[-1].any(), 'not tight')
        # Rather than enumerating foreground pixels, find transitions within each column.
        edges = np.diff(np.pad(m.T, ((0, 0), (1, 1))), axis=1)
        col, row = np.nonzero(edges)
        stops = (col+x)*height + row+y
        if h == height and w > 1:
            stops, multiplicity = np.unique(stops, return_counts=True)
            stops = stops[multiplicity % 2 == 1]
        require(len(stops) % 2 == 0 and len(stops) > 0, 'unpaired foreground edges')
        counts = np.diff(np.r_[0, stops, height*width]).tolist()
    return coco.frPyObjects({'size':[height, width], 'counts':counts}, height, width)


def rect_rle(b, h, w):
    # Determine support by enumerating coordinates, not by rounding the box.
    x, y, r, q = b
    xs, ys = np.arange(w)+.5, np.arange(h)+.5
    a, t = np.flatnonzero((x <= xs) & (xs < r)), np.flatnonzero((y <= ys) & (ys < q))
    if not len(a) or not len(t):
        return encode([0, 0, 0, 0, ''], h, w)
    box = np.array([[a[0], t[0], len(a), len(t)]], dtype=np.float64)
    return coco.frPyObjects(box, h, w)[0]


def official_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), float)
    return coco.iou(a, b, [0]*len(b))


def maxcard(matrix, threshold):
    if not matrix.size:
        return 0
    return int((maximum_bipartite_matching(csr_matrix(matrix >= threshold), perm_type='column') >= 0).sum())


def assignment(matrix, threshold):
    # Independently verify the primary (cardinality) objective even if ties exist.
    n = maxcard(matrix, threshold)
    x, y = linear_sum_assignment(np.where(matrix < threshold, 0., -matrix - min(matrix.shape) - 1))
    chosen = [(int(i), int(j)) for i, j in zip(x, y, strict=True) if matrix[i, j] >= threshold]
    require(n == len(chosen), 'Hungarian missed a possible match')
    return chosen


def inside(box, zone, full):
    if not zone:
        return True
    l, t, w, h = zone
    a, b, c, d = box
    if full:
        return l <= a and t <= b and c <= l+w and d <= t+h
    return 2*l <= a+c <= 2*(l+w) and 2*t <= b+d <= 2*(t+h)


def close(a, b):
    l, t, w, h = a
    x, y, u, v = b
    common = max(0, min(l+w, x+u) - max(l, x))*max(0, min(t+h, y+v) - max(t, y))
    return min(w*h, u*v) > 0 and common >= min(w*h, u*v)*.1


def box_ratings(boxes, truth):
    """Same box convention as the study: unfloored [x, y, width, height]."""
    a = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    a[:, 2:] -= a[:, :2]
    b = np.asarray(truth, dtype=np.float64).reshape(-1, 4)
    return official_iou(a, b)


def image(out, ref, w, h, saved, tally):
    ann = ref['items']
    expected = [coco.merge(coco.frPyObjects(a['segmentation'], h, w)) for a in ann]
    pred = {k:[encode(a, h, w) for a in v] for k, v in out['masks'].items()}
    pred['R'] = [rect_rle(b, h, w) for b in out['boxes']['Y']]
    n = len(pred['Y'])
    for i in range(n):
        y, f, nn, s, z, c, g = [pred[k][i] for k in 'YFNSZCG']
        if i not in out['neg']:
            require(f == nn, 'untriggered rival changed prediction')
            tally['neg_fallback'] += 1
        if i not in out['zoom']:
            require(c == nn and s == z, 'uncropped intervention')
            tally['zoom_fallback'] += 1
        majority = coco.merge([coco.merge([p, q], intersect=True)
                               for p, q in ((y, nn), (y, c), (nn, c))])
        require(int(coco.area(coco.merge([majority, g]))) ==
                int(coco.area(coco.merge([majority, g], intersect=True))), 'majority mismatch')
        tally['votes'] += 1
    matrices = {k: official_iou(pred[k], expected) for k in ARMS}
    for rule in ('stats', 'full') if ref['zone'] else ('stats',):
        actual = saved[rule]
        zone = ref['zone']
        ids = []
        for j, a in enumerate(ann):
            x, y, width, height = a['bbox']
            if inside([x, y, x+width, y+height], zone, rule == 'full'):
                ids.append(j)
        boxes = [ann[j]['bbox'] for j in ids]
        pairs = [(u, v) for u, v in itertools.combinations(range(len(ids)), 2) if close(boxes[u], boxes[v])]
        tiny = {i for i, j in enumerate(ids) if int(coco.area(expected[j])) < 1024}
        for k in ARMS:
            pb = out['boxes'][k if k in 'VHY' else 'Y']
            indices = [i for i, b in enumerate(pb) if inside(b, zone, rule == 'full')]
            mat = matrices[k][np.ix_(indices, ids)]
            matches = assignment(mat, .75)
            matched = {j for i, j in matches}
            bbox = box_ratings([pb[i] for i in indices], boxes)
            fixed_pairs = assignment(bbox, .5)
            new = dict(images=1, gt=len(ids), pred=len(indices), tp50=maxcard(mat, .5), tp75=len(matched),
                       pairs=len(pairs), pair75=sum(i in matched and j in matched for i, j in pairs),
                       blank=sum(int(coco.area(pred[k][i])) == 0 for i in indices),
                       small=len(tiny), small75=len(matched & tiny), anchors=len(fixed_pairs),
                       fixed75=int(sum(mat[u, v] >= .75 for u, v in fixed_pairs)),
                       fixed_iou_1e6=sum(round(float(mat[u, v])*1e6) for u, v in fixed_pairs))
            for name, result in new.items():
                require(actual[k][name] == result,
                        f'{rule}/{k}/{name}: {actual[k][name]} vs {result}')
            tally['values'] += len(new)
            tally['tables'] += 1
            tally['bipartite'] += 3
        tally['images_'+rule] += 1


def audit_field(out, w, h, saved, tally):
    yy, cc = [[encode(m, h, w) for m in out['masks'][k]] for k in 'YC']
    boxes = [[x, y, r-x, q-y] for x, y, r, q in out['boxes']['Y']]
    diag = np.diag(official_iou(yy, cc))
    nearby = [(i, j) for i, j in itertools.combinations(range(len(boxes)), 2) if close(boxes[i], boxes[j])]
    result = dict(images=1, proposals=len(yy), near=len(nearby), zoom=len(out['zoom']), negative=len(out['neg']),
                  blank=sum(int(coco.area(c)) == 0 for c in cc), agree75=int(sum(diag >= .75)),
                  discord50=int(sum(diag < .5)), agreement_1e6=sum(round(float(v)*1e6) for v in diag))
    for k, seq in [('Y', yy), ('C', cc)]:
        total = 0
        for i, j in nearby:
            den = min(int(coco.area(seq[i])), int(coco.area(seq[j])))
            if den > 0 and 10*int(coco.area(coco.merge([seq[i], seq[j]], intersect=True))) >= den:
                total += 1
        result['touch10_'+k] = total
    require(result == saved['site'], 'panel diagnostic mismatch')
    tally['panels'] += 1
    tally['panel_values'] += len(result)


def main():
    start = perf_counter()
    inputs = locked()
    metrics = load(LAB/'metrics.json')
    require(sha(LAB/'scored-private.json') == metrics['provenance']['score_rows'], 'scores changed')
    refs = get_refs(inputs['public'])
    scores = iter(load(LAB/'scored-private.json'))
    tally = Counter()
    for kind in ['public', 'site']:
        if kind not in inputs:
            continue
        for k, (i, j, r, p) in enumerate(packets(inputs[kind], kind)):
            out = open_packet(i, j, r, p)
            s = next(scores)
            require(s['source'] == r['source'], 'wrong grouping')
            if kind == 'site':
                audit_field(out, *r['size'], s, tally)
            elif (r['source'], r['key']) in refs:
                image(out, refs[r['source'], r['key']], *r['size'], s, tally)
            else:
                require('stats' not in s and s['flags']['skipped'] == 1, 'missing reference not excluded')
                tally['missing'] += 1
            if (k+1) % 200 == 0:
                print(kind, k+1, round(perf_counter()-start, 2), flush=True)
    require(next(scores, None) is None, 'extra scores')
    summary = dict(checks=dict(tally), mismatches=0, metrics=sha(LAB/'metrics.json'), script=sha(__file__))
    save(LAB/'audit.json', summary, True)
    print(summary, 'elapsed', round(perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    main()
