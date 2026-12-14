"""Recount published results independently of the SciPy matching and aggregation code."""
from collections import Counter
from math import isclose, sqrt

from inputs import ROOT, NAMES, SPLITS, digest, read_json, write_json
from verify import open_seal


def same_region(box, other):
    if box is None:
        return False
    x, y, r, b = box
    i, j, k, l = other
    intersection = max(0, min(r, k)-max(x, i))*max(0, min(b, l)-max(y, j))
    return intersection > 0 and 3*intersection >= (r-x)*(b-y)+(k-i)*(l-j)


def cardinality(pred, known):
    """Simple augmenting paths. This is independent of the weighted matching package."""
    allow = [[j for j, g in enumerate(known) if same_region(p, g)] for p in pred]
    taken = {}

    def offer(i, visited):
        for j in allow[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in taken or offer(taken[j], visited):
                taken[j] = i
                return True
        return False
    for i in range(len(allow)):
        offer(i, set())
    return len(taken)


def within_frame(key, row, labeled, after, im, summary):
    from inputs import panels
    _, layout = panels(im, key)
    start, end, xsize, ysize = layout[0]
    size = row['references']['native']['size']
    for mode in NAMES:
        if mode in row['references']:
            item = row['references'][mode]
            ox, fx, fy = 0, size[0]/item['size'][0], size[1]/item['size'][1]
            boxes = item['coords']
        else:
            boxes = row['policies'][mode]['positions']
            ox, fx, fy = start, (end-start)/xsize, size[1]/ysize
        assert len(boxes) == after['estimates'][mode]['n']
        if not labeled.has_instances:
            continue
        mapped = [None if b is None else [ox+fx*b[0], fy*b[1], ox+fx*b[2], fy*b[3]]
                  for b in boxes]
        total = cardinality(mapped, labeled.boxes)
        assert total == after['estimates'][mode]['location']['tp']
        summary['location_images'] += 1
        summary['matched_boxes'] += total
        if mode in row['references']:
            continue
        truth_ids = after['parts']['local_labels']
        cases = Counter()
        for group in row['policies'][mode]['groups']:
            ids = [truth_ids[c].get(str(k)) for c, k in group]
            for j, b in enumerate(ids):
                for a in ids[:j]:
                    cases['untested_pairs' if a is None or b is None
                          else 'wrong_pairs' if a != b else 'consistent_pairs'] += 1
        value = after['estimates'][mode]['identity']
        assert all(cases[k] == value[k] for k in ('untested_pairs', 'wrong_pairs', 'consistent_pairs'))
        summary['pair_labels_recounted'] += sum(cases.values())


def run():
    from inputs import photos
    _, _, rows = open_seal()
    from annotations import release
    labels, _ = release(rows)
    metrics = read_json(ROOT/'metrics.json')
    assert metrics['seal_sha256'] == digest(ROOT/'seal.json')
    assert metrics['scored_sha256'] == digest(ROOT/'scored-local.json')
    data = read_json(ROOT/'scored-local.json')
    checked = Counter()
    for r, a, (k, raw, img) in zip(rows, data, photos(), strict=True):
        assert r['key'] == a['key'] == k
        assert labels[k].count == a['truth']
        within_frame(k, r, labels[k], a, img, checked)
        checked['photos'] += 1
    for split in (*SPLITS, 'annotated', 'overall'):
        select = [r for r in rows if (split == r['key'].split('/')[0] or split == 'overall'
                  or (split == 'annotated' and labels[r['key']].has_instances))]
        truth = [labels[r['key']].count for r in select]
        for name in NAMES:
            predicted = [len(r['references'][name]['scores']) if name in NAMES[:3]
                         else len(r['policies'][name]['groups']) for r in select]
            delta = [p-y for p, y in zip(predicted, truth)]
            ref = metrics['splits'][split]['counts'][name]
            assert ref['exact'] == delta.count(0)
            assert ref['within_one'] == sum(abs(i) <= 1 for i in delta)
            assert ref['signed'] == sum(delta)
            assert ref['reference'] == sum(truth)
            assert isclose(ref['mae'], sum(map(abs, delta))/len(select))
            assert isclose(ref['rmse'], sqrt(sum(i**2 for i in delta)/len(select)))
            checked['count_cells'] += 1
            checked['full_source_count_checks'] += len(select) if split == 'overall' else 0
    print(checked)
    write_json(ROOT/'audit.json', dict(seal=metrics['seal_sha256'], checked=checked))


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Use Python without -O during validation')
    run()
