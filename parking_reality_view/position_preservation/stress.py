"""Diagnostic queries AFTER sealing and scoring. Never drop a camera from the headline."""
from io import BytesIO
import zipfile
import numpy as np

from project import LAB, EPFL, write_json, read_json, digest
from decisions import verify, STAMP
from rate import public_labels
from measure import match
from preserve import selected, matrix
from fuse import iou


def max_iou(boxes, refs):
    return iou(boxes, refs).max(axis=1, initial=0.)


def inside(boxes, refs):
    points = ((boxes[:, :2]+boxes[:, 2:])/2)[:, None, :]
    return ((points >= refs[None, :, :2]) & (points <= refs[None, :, 2:])).all(-1).any(1)


def bucket(condition):
    return 'hit' if condition else 'not_matched'


def categories(row, gt, proposals):
    remain = sorted(set(range(len(gt))) - set(match(matrix(row['native'])[:, :4], gt).values()))
    hit = match(proposals, gt[remain])
    return [bucket(i in hit) for i in range(len(proposals))]


def other_classes():
    others = {}
    with zipfile.ZipFile(EPFL/'public'/'multiclass_ground_truth.zip') as archive:
        for k in archive.namelist():
            if not k.endswith('.txt') or not ('_person/' in k or '_bus/' in k):
                continue
            t, c = k.split('det_frame')[-1].split('_cam')
            others.setdefault(f'{int(c[:-4])}/{int(t)}',[]).append(np.loadtxt(
                BytesIO(archive.read(k)), ndmin=2).reshape(-1, 4))
    return {k: np.vstack(v) for k, v in others.items()}


def relation(photo_rows):
    _, labels = public_labels()
    other = other_classes()
    result = {}
    all_empty = np.empty((0,4))
    for cam in range(6):
        rows = [r for r in photo_rows if r['dataset']=='epfl' and int(r['key'].split('/')[0]) == cam]
        if len(rows) != 121:
            raise ValueError('Expected 121 test times per EPFL view')
        each = [labels.get(f'{cam}/{i}', all_empty) for i in range(1,243)]
        prior = np.vstack(each[:121])
        alltimes = np.vstack(each)
        for mode in 'BCD':
            timeline = []
            for r in rows:
                key = r['key']
                orig = matrix(r['native'])[:, :4]
                boxes = selected(r['evidence'],mode)
                coords = boxes[:, :4]
                gt = labels.get(key,all_empty)
                err = categories(r, gt, coords)
                matched_at_origin = max_iou(coords, gt)
                max_other = max_iou(coords, other.get(key, all_empty))
                reused = max_iou(coords, orig)
                center = inside(coords, gt)
                for j, b in enumerate(coords):
                    timeline.append(dict(key=key, box=b, confidence=boxes[j,4], flag=err[j],
                        intersects=matched_at_origin[j] > 0, in_car=center[j], overlaps_near=matched_at_origin[j] >= .25,
                        other_overlap=max_other[j] >= .5, overlaps_original=reused[j] > 0))
            all_boxes = np.array([r['box'] for r in timeline]).reshape(-1,4)
            older = max_iou(all_boxes,prior)
            peak = max_iou(all_boxes,alltimes)
            visited = inside(all_boxes,alltimes)
            same = iou(all_boxes,all_boxes) >= .5
            # A separate hit or absence of an annotation elsewhere is not identity proof.
            for index, info in enumerate(timeline):
                info['prior_hit'] = older[index] >= .5
                info['any_hit'] = peak[index] >= .5
                info['any_center'] = visited[index]
                info['repeats'] = len({timeline[u]['key'] for u in np.flatnonzero(same[index])})-1
                x, y, b, h = info['box']
                info['edge'] = min(x/360,y/288,1-b/360,1-h/288) <= .01
            data = {}
            for flag in ('not_matched','hit'):
                subset = [v for v in timeline if v['flag']==flag]
                n = len(subset)
                fields = ['intersects', 'in_car', 'overlaps_near', 'other_overlap', 'overlaps_original',
                          'prior_hit','any_hit','any_center','edge']
                data[flag] = dict(n=n, photos=len({e['key'] for e in subset}),
                    **{k:int(sum(int(v[k]) for v in subset)) for k in fields},
                    elsewhere=sum(v['repeats'] > 0 for v in subset),
                    another_times_max=max([v['repeats'] for v in subset],default=0),
                    other_times_median=float(np.median([v['repeats'] for v in subset])) if n else None,
                    confidence_median=float(np.median([v['confidence'] for v in subset])) if n else None)
            result.setdefault(mode,{})[str(cam)] = data
    return result


def comparable(records):
    """Fairness check after new positions outside an official scoring area are removed."""
    out = {}
    for key, rows in records.items():
        if 'tp' not in rows[0]['A']:
            continue
        same = [r for r in rows if r['C']['added'] == r['D']['added']]
        worse = lambda r:r['C']['correct_add'] < r['D']['correct_add']
        better = lambda r:r['C']['correct_add'] > r['D']['correct_add']
        out[key] = dict(n=len(rows),same_after_mask=len(same),
                   affected=len(rows)-len(same),added_equal_budget=sum(r['C']['added'] for r in same),
                   hit_C=sum(r['C']['correct_add'] for r in same),hit_D=sum(r['D']['correct_add'] for r in same),
                   c_better=sum(map(better,same)),c_worse=sum(map(worse,same)))
    return out


def main():
    records, _ = verify()
    judged = read_json(LAB/'post-score-local.json')
    evidence = read_json(LAB/'metrics.json')
    if digest(STAMP) != evidence['seal']:
        raise ValueError('Inconsistent release')
    results = relation(records['photos'])
    for policy, by_cam in results.items():
        x = evidence['totals']['epfl_all'][policy]['positions']
        assert sum(v['not_matched']['n'] for v in by_cam.values()) == x['extra']-x['extra_hit']
    out = dict(post_hoc=True, seal=evidence['seal'], comparable=comparable(judged), epfl=results)
    write_json(LAB/'diagnostics.json', out)
    print(out['comparable'])
    print(results['C']['5'])


if __name__ == '__main__':
    main()
