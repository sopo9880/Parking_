"""Appendix: compare stationary link proposals without reading any annotation or score."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from data import LAB, save, require, sha, load, source
from geometry import match, overlaps, blob, bb
from registry import open_packet, photosig

MODES = 'BYC'


def consecutive(rows):
    earlier = {}
    for i, row in enumerate(rows):
        if row['source'] != 'cnr':
            continue
        cam, day, minutes = row['key'].split('/')
        minute = int(minutes)
        group = cam, day
        if group in earlier:
            j, prev = earlier[group]
            require(minute > prev, 'ambiguous timestamp')
            yield j, i, minute-prev
        earlier[group] = i, minute


def propose(last, now, shape):
    boxes = [np.array(t['boxes']['Y'], float).reshape(-1,4) for t in (last,now)]
    mat = {'B':bb(*boxes)}
    for m in 'YC':
        a, b = [[blob(q,shape) for q in t['masks'][m]] for t in (last, now)]
        mat[m] = overlaps(a, b)
    return {k:sorted([l,r] for l,r in match(mat[k],.5).items()) for k in MODES}


def keysig(rows):
    pairs = list(consecutive(rows))
    d = hashlib.sha256()
    for i, row in enumerate(rows):
        if row['source'] == 'cnr':
            d.update(bytes.fromhex(sha(LAB/'public'/f'{i:04d}-0.json')))
    return dict(n=sum(t<=30 for _,_,t in pairs), longer=sum(t>30 for _,_,t in pairs),
                cnr=d.hexdigest(), plan=sha(LAB/'plan.json'), code=sha(__file__),
                match=sha(Path(__file__).with_name('geometry.py')))


def get_rows():
    rows = load(LAB/'public-images.json') if load(LAB/'plan.json').get('public_only') else source('public')[1]
    photosig(rows)
    return rows


def run():
    rows = get_rows()
    seal = keysig(rows)
    links = []
    pending = {}
    for j,i,gap in consecutive(rows):
        if gap > 30:
            continue
        pair = []
        for n in (j,i):
            r = rows[n]
            if n not in pending:
                pending[n] = open_packet(n,0,r,LAB/'public'/f'{n:04d}-0.json')
            pair.append(pending[n])
        links.append(dict(left=j, right=i, minutes=gap,
                          pairs=propose(*pair,rows[i]['size'][::-1])))
        pending.pop(j)
    require(len(links) == seal['n'] and seal == keysig(rows), 'prediction changed')
    save(LAB/'links-private.json',links)
    seal['links'] = sha(LAB/'links-private.json')
    save(LAB/'links-seal.json',seal,True)
    print('anonymous link proposals:', seal, flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    run()
