"""Read only the sealed paired run. Geometry derived from image dimensions, not annotation data."""
from collections import defaultdict
import numpy as np

from project import LAB, METHODS, digest, read_json, write_json
from resample import files, MARK
from decisions import tick, verify
from preserve import matrix


def restore(record):
    # No re-selection. Convert both raw detections and selected coordinates back to the
    # parent source just once. The scale factors are set by the paired image dimensions.
    multiplier = np.array([1000/360,750/270]*2)
    data = record['evidence']
    base = matrix(record['frame']).copy()
    base[:, :4] *= multiplier
    entries = []
    for a in data['additions']:
        b = np.array(a['box'])
        b[:4] *= multiplier
        entries.append(dict(a, box=b.tolist()))
    return dict(key=record['key'],native=base,evidence=dict(data,additions=entries))


def run():
    rows = list(files())
    blind, _ = verify()
    original = [r for r in blind['photos'] if r['dataset']=='cnr']
    if [r['key'] for r in rows]!=[r['key'] for r in original]:
        raise ValueError('Different frame selection')
    from rate import compare,report,public_labels
    from instance_audit import allowed
    from stress import comparable
    labels,_ = public_labels()
    sides = defaultdict(list)
    by = defaultdict(list)
    outcomes = {}
    source = read_json(LAB/'post-score-local.json')
    for r in rows:
        k = tick(r['key'])
        if k not in labels:
            continue
        rect, gt = labels[k]
        norm = np.array([1000,750,1000,750])
        def inside(x, rule):
            return allowed(x/norm,rect,rule)
        restored = restore(r)
        for rule in ('center','full'):
            z = compare(restored, gt*norm, inside, rule)
            sides['cnr_'+rule].append(z)
            if rule == 'center':
                by[str(k[0])].append(z)
    for split, part in sides.items():
        before = source[split]
        if not all(a['A']['truth'] == b['A']['truth'] for a,b in zip(before,part,strict=True)):
            raise ValueError('Reference scope mismatch')
        outcomes[split] = {}
        for k in METHODS:
            raw = np.array([r[k]['tp'] for r in before])
            small = np.array([r[k]['tp'] for r in part])
            loss = np.array([abs(r[k]['n_pred']-r[k]['truth']) for r in part])
            ref = np.array([abs(r[k]['n_pred']-r[k]['truth']) for r in before])
            outcomes[split][k] = dict(more_hits=int(sum(small>raw)),fewer_hits=int(sum(small<raw)),
                 retained_number=int(sum(small==raw)),count_error_lower=int(sum(loss<ref)),
                 count_error_higher=int(sum(loss>ref)),count_same_error=int(sum(loss==ref)))
    ms = [r['ms'] for r in rows]
    info = dict(seal=digest(MARK), parent_seal=digest(LAB/'decisions-seal.json'), analysis_only=True,
                images=len(rows), calls=4*len(rows), totals={k:report(v) for k,v in sides.items()},
                groups={k:report(v) for k,v in by.items()}, paired=outcomes, comparable=comparable(sides),
                compute=dict(seconds=sum(ms)/1000, p50_p95_p99_max_ms=np.percentile(ms,[50,95,99,100]),
                 peak_mib={k:max(r[k] for r in rows)/2**20 for k in ('rss','vram_alloc','vram_reserved')}))
    write_json(LAB/'scale.json',info)
    for k,v in info['totals']['cnr_center'].items():
        p=v['positions']
        print(k,v['mae'],p['f1'],p['joint'],p['extra_hit'],p['extra'],p['extra_precision'])


if __name__ == '__main__':
    run()
