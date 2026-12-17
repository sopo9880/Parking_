"""Resolve the held-out sources and run I only where there is no SR01 base cache."""
from collections import Counter, defaultdict
from datetime import datetime
from time import perf_counter
from records import (LAB, META, PRIOR, original, need, sig, sha, save, read, group,
                     info, archive, fixed, code, prior, BASE, CNR)
from common import image, sample, I_SHA, I_CFG, V8_SHA, environment
from inputs import pairs
import cv2


def adjacency(data):
    n = 0
    order = {}
    for name in {r['cam'] for r in data['frames'].values()}:
        tree = META / ('PKLot/' + name.upper() if not name.startswith('cnr') else
                       'CNRPark-EXT/camera' + name.rsplit('-', 1)[1])
        files = [(datetime.strptime(p.stem, '%Y-%m-%d_%H_%M_%S'), p.relative_to(META).as_posix())
                 for p in tree.rglob('*.jpg')]
        need(len(files) > 0, 'empty source')
        order.update({path: j for j, (_, path) in enumerate(sorted(files))})
    for p in data['pairs']:
        i, j = [order[data['frames'][str(k)]['path']] for k in p[:2]]
        need(i < j, 'wrong original order')
        n += int(j > i+1)
    return n


def prepare():
    old = prior()
    prior_keys = set(old['frames']) | set(original('x')['frames'])
    frames, extra = {}, []
    counts = {}
    for cam in ('ufpr05', CNR[0]):
        fixed(archive(cam), read(PRIOR / 'split.json')['hash'][cam])
        all_rows = info(cam)
        dates = sorted({r['day'] for r in all_rows})[:2]
        earlier = {r['uid'] for r in sample(all_rows, 256)} if cam == 'ufpr05' else set()
        selected = [r for r in all_rows if r['day'] in dates]
        by_id = {r['uid']:r for r in selected}
        eligible = pairs(selected, [1])
        kept = [(u, v) for u, v in eligible if all(
            str(k) not in prior_keys and k not in earlier for k in (u,v))]
        for k in sorted({j for row in kept for j in row}):
            r = by_id[k]
            b, frame = image(r)
            frames[str(k)] = dict(r, sha=sig(b), pixel=sig(frame))
        extra.extend(kept)
        counts[cam] = dict(eligible=len(eligible), kept=len(kept),
                           frames=len({j for row in kept for j in row}), excluded=len(eligible)-len(kept))
    current = dict(frames=frames, pairs=extra)
    proof = save('extra-private.json', current, False)
    hashes = {k:set() for k in ('uid', 'sha', 'pixel')}
    overview = {}
    for stage in ('train', 'dev', 'test', 'x', 'extra'):
        table = original(stage) if stage != 'extra' else current
        for k in hashes:
            vals = {r[k] for r in table['frames'].values()}
            need(not (hashes[k] & vals) and len(vals) == len(table['frames']), 'overlap ' + stage)
            hashes[k].update(vals)
        overview[stage] = dict(pairs=len(table['pairs']), frames=len(table['frames']),
                               days=len({r['day'] for r in table['frames'].values()}),
                               by_camera=dict(Counter(r['cam'] for r in table['frames'].values())))
        if stage not in ('train', 'test'):
            overview[stage]['not_adjacent'] = adjacency(table)
    pub = dict(base=BASE, code=code('records.py', 'prepare.py', 'PROTOCOL_ko.md'),
               split=overview, extra=proof, extra_selection=counts, repeated_frames=0,
               repeated_bytes=0, repeated_pixels=0, digests_checked_per_field=len(hashes['uid']))
    save('sources.json', pub)
    print('split', overview, counts, flush=True)


def base(stage, model):
    source = original(stage)
    payload = {}
    st = perf_counter()
    for i, r in enumerate(source['frames'].values()):
        raw = image(r)[1]
        _, det = model(raw)
        payload[r['pixel']] = det.tolist()
        if (i+1) % 500 == 0:
            print(stage, i+1, 'of', len(source['frames']), flush=True)
    print(stage, len(payload), 'images', round(perf_counter()-st, 2), 's', flush=True)
    proof = save('base-' + stage + '-private.json', payload, False)
    save('base-' + stage + '.json', dict(stage=stage, images=len(payload),
         boxes=sum(len(v) for v in payload.values()), private=proof, sources=sha(LAB / 'sources.json'),
         weights=I_SHA, recipe=I_CFG, init=V8_SHA, env=environment(),
         code=code('records.py', 'prepare.py', 'PROTOCOL_ko.md')))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    prepare()
    from network import initialize, Extractor
    initialize()
    detector = Extractor()
    for stage in ['train', 'extra']:
        if (LAB / ('base-' + stage + '.json')).exists():
            saved = read(LAB / ('base-' + stage + '.json'))
            need(saved['code'] == read(LAB / 'sources.json')['code'] and saved['sources'] ==
                 sha(LAB / 'sources.json'), 'changed base')
            fixed(LAB / ('base-' + stage + '-private.json'), saved['private'])
            continue
        base(stage, detector)
