"""Check overlap with the earlier CNRPark images before opening any new labels."""
import hashlib
import time
from collections import Counter

import cv2 as cv
import numpy as np

from inputs import CNR, ROOT, ZIP, decode, digest, photos, read_json, write_json


def signature(b, im):
    desc = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (32, 24), interpolation=cv.INTER_AREA)
    desc = desc.reshape(-1).astype(np.float32)
    desc -= desc.mean()
    desc /= max(np.linalg.norm(desc), 1e-9)
    return (hashlib.sha256(b).hexdigest(), hashlib.sha256(im.tobytes()).hexdigest(),
            f'{im.shape[1]}x{im.shape[0]}', desc)


def reference():
    paths = sorted(f for i in range(1, 10) for f in (CNR/f'camera{i}').rglob('*.jpg'))
    if len(paths) != 4073:
        raise ValueError('Expected the previous 4073 CNRPark-EXT frames')
    refs = []
    for f in paths:
        b = f.read_bytes()
        refs.append(signature(b, decode(b)))
    raw, pixels, sizes, tiny = zip(*refs)
    np.savez(ROOT/'cnr-signatures.npz', raw=raw, pixels=pixels, sizes=sizes, tiny=tiny)
    print('Reference index', len(refs), Counter(sizes), flush=True)


def check():
    with np.load(ROOT/'cnr-signatures.npz', allow_pickle=False) as r:
        old, decoded, tiny = set(r['raw']), set(r['pixels']), r['tiny']
    records = [signature(raw, im) for _, raw, im in photos()]
    files, pixels, sizes, desc = zip(*records)
    sims = (np.array(desc) @ tiny.T).max(axis=1)
    report = dict(archive_sha256=digest(ZIP), total=len(records), cnr=len(tiny),
                  resolutions=dict(Counter(sizes)), distinct_jpeg=len(set(files)),
                  distinct_decoded=len(set(pixels)), cnr_same_jpeg=len(set(files) & old),
                  cnr_same_decoded=len(set(pixels) & decoded),
                  cnr_image_correlation_32x24_nearest_median_p95_max=np.percentile(sims, [50, 95, 100]),
                  cnr_nearest_at_least_0_95=(sims >= .95).sum())
    print(report)
    write_json(ROOT/'inventory.json', report)


if __name__ == '__main__':
    import sys
    start = time.perf_counter()
    cv.setNumThreads(1)
    if '--use-index' not in sys.argv:
        reference()
    if ZIP.exists():
        check()
    else:
        print('Place the published archive in the local lab and rerun with --use-index')
    print('Seconds', round(time.perf_counter()-start, 2))
