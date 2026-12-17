"""Run only once the entire local packet collection has been sealed."""
from collections import Counter
from time import perf_counter

import cv2

from data import LAB, HERE, save, sha, load
from registry import locked, packets, open_packet, get_refs, PHOTO_DIGEST, META_DIGEST, NDIS_DIGEST
from geometry import score, field
from aggregate import aggregate

SCORERS = ['registry.py', 'geometry.py', 'aggregate.py', 'score.py']


def records(rows, refs):
    for k, (i, j, r, dst) in enumerate(packets(rows, 'public')):
        out = open_packet(i, j, r, dst)
        info = dict(source=r['source'], ms=out['ms'])
        flags = Counter(images=1, labeled=0, skipped=0, proposals=len(out['boxes']['Y']),
                        negative=len(out['neg']), zoom=len(out['zoom']), windows=out['ncrops'])
        info['flags'] = flags
        ref = refs.get((r['source'], r['key']))
        if ref is not None:
            flags['labeled'] = 1
            info.update(condition=ref['condition'], block=ref['block'])
            for rule, stats, ablate in score(out, ref, r['size'][::-1]):
                if rule == 'center':
                    info.update(stats=stats, compare=ablate)
                else:
                    info['full'] = stats
        else:
            flags['skipped'] = 1
        yield info
        if (k+1) % 200 == 0:
            print('scored', k+1, flush=True)


def run():
    cv2.setNumThreads(1)
    before = perf_counter()
    inputs = locked()
    print('verified prediction seal', sha(LAB/'lock.json'), flush=True)
    refs = get_refs(inputs['public'])
    rows = list(records(inputs['public'], refs))
    if 'site' in inputs:
        for i, j, row, dst in packets(inputs['site'], 'site'):
            out = open_packet(i, j, row, dst)
            rows.append(dict(source='site', panel=('TL','BL','BR')[j], ms=out['ms'],
                             site=field(out, row['size'][::-1])))
    save(LAB/'scored-private.json', rows)
    metrics = aggregate(rows)
    plan = load(LAB/'plan.json')
    metrics['provenance'] = dict(predictions=sha(LAB/'lock.json'), score_rows=sha(LAB/'scored-private.json'),
                               public_pixels=PHOTO_DIGEST, meta_labels=META_DIGEST, ndis_archive=NDIS_DIGEST,
                               runtime=plan['versions'], models=plan['models'], inference=plan['code'],
                               evaluation={k:sha(HERE/k) for k in SCORERS})
    save(LAB/'metrics.json', metrics, True)
    print('gate', metrics['gate'], 'seconds', round(perf_counter()-before, 1), flush=True)


if __name__ == '__main__':
    run()
