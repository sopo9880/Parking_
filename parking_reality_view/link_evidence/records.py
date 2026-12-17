"""Immutable SR01 inputs and isolated LE01 private files, Python 3.12."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / 'reports' / 'link-evidence'
PRIOR = REPORT.parent / 'reveal-detector'
SOURCE = HERE.parent / 'reveal_detector'
HOME = Path(os.getenv('LOCALAPPDATA', Path.home()))
LAB = Path(os.getenv('LE_STORE', HOME / 'ParkingLinkEvidence20261217')).resolve()
SR = Path(os.getenv('LE_INPUT', HOME / 'ParkingReveal20261217')).resolve()
META = Path(os.getenv('PARKING_METAPKLOT', Path.home() / 'OneDrive/Desktop/parking_slot_engine/user_data/datasets/metapklot_cnr/upstream_full')).resolve()
SEED = 173761
BOOT = 20000
BASE = '6f33e0979fdc2991e2533a3b4667ca913c96b5cc'


def need(ok, note):
    if not ok:
        raise ValueError(note)


need(__debug__, 'do not use -O')
need(not any((d / '.git').exists() for d in (LAB, *LAB.parents)), 'storage inside Git')
need(not any(LAB.is_relative_to(p) or p.is_relative_to(LAB)
             for p in (HERE.parent.parent, SR, META)), 'use separate private storage')
os.environ.update(SR_STORE=str(SR), YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                  ULTRALYTICS_HUB='false', HF_HUB_OFFLINE='1', DO_NOT_TRACK='1',
                  OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
sys.path.insert(0, str(SOURCE))
from common import chain, dump, read, sha, sig, fixed, group, PK, CNR  # noqa: E402
from inputs import info, archive, images, records, raw  # noqa: E402
os.environ['YOLO_CONFIG_DIR'] = str(LAB / 'settings')


def save_bytes(path, data):
    p = Path(path).resolve()
    need(p.is_relative_to(LAB), 'storage path')
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        need(sha(p) == sig(data), 'refusing to overwrite ' + p.name)
    else:
        tmp = p.with_suffix('.tmp-' + str(os.getpid()))
        with tmp.open('xb') as f:
            f.write(data)
        tmp.rename(p)
    return sig(data)


def save(name, value, pretty=True):
    return save_bytes(LAB / name, dump(value, pretty))


def code(*names):
    return {n: sha(HERE / n) for n in names}


def prior():
    split = read(PRIOR / 'split.json')
    for key, val in split['code'].items():
        fixed(SOURCE / key, val)
    need(read(PRIOR / 'calibration.json')['cut']['B'] == .30, 'SR01 geometry changed')
    fixed(SOURCE / 'associate.py', read(PRIOR / 'test-config.json')['code']['associate.py'])
    return read(fixed(SR / 'roster-private.json', split['roster']))


def original(stage):
    if stage == 'x':
        return read(fixed(SR / 'exchange/roster-private.json',
                          read(PRIOR / 'x-seal.json')['source']))
    if stage == 'extra':
        return read(fixed(LAB / 'extra-private.json', read(LAB / 'sources.json')['extra']))
    data = prior()
    pairs = data[stage]
    return dict(frames={str(k): data['frames'][str(k)] for p in pairs for k in p}, pairs=pairs)


def pairlist(stage):
    data = original(stage)
    frames = data['frames']
    out = []
    for pair in data['pairs']:
        x, y = (frames[str(k)] for k in pair[:2])
        need(x['cam'] == y['cam'] and x['day'] == y['day']
             and 0 < y['sec'] - x['sec'] <= 1860 and x['size'] == y['size'], 'invalid time pair')
        out.append((x, y))
    return out


def boxes(stage):
    """Check every stored packet against the public chain, not just the roster."""
    pairs = pairlist(stage)
    if stage in ('extra', 'train'):
        q = read(LAB / ('base-' + stage + '.json'))
        body = read(fixed(LAB / ('base-' + stage + '-private.json'), q['private']))
        need(q['images'] == len(body) == len(original(stage)['frames']), 'detector coverage')
        return [(body[x['pixel']], body[y['pixel']]) for x, y in pairs]
    need(stage in ('dev', 'test', 'x'), 'source')
    seal = read(PRIOR / (stage + '-seal.json'))
    values, digests = [], []
    seen = {}
    for i, (x, y) in enumerate(pairs):
        key = [x['pixel'], y['pixel']]
        p = SR / (f'exchange/pred/{i:04d}.json' if stage == 'x' else f'{stage}/{i:05d}.json')
        payload = p.read_bytes()
        digests.append(sig(payload))
        row = json.loads(payload)
        if stage == 'x':
            need(row['order'] == i and row['pair'] == key, 'X pair order')
            a, b = [v['boxes'] for v in row['inputs']]
        else:
            need(row['index'] == i and row['inputs'] == key, 'source pair order')
            a, b = row['raw']['I0'], row['raw']['I']
        for k, r in zip(key, (a, b)):
            need(seen.setdefault(k, r) == r, 'repeated frame disagrees')
        values.append((a, b))
    need(len(pairs) == seal['n'] and chain(digests) == seal['outputs'], 'broken SR01 chain')
    return values


def labels(stage):
    """Read only the selected cars, after prediction, from pinned original archives."""
    source = original(stage)
    selected = source['frames']
    wanted = {}
    for row in selected.values():
        wanted.setdefault(row['cam'], set()).add(row['uid'])
    output = {}
    for cam, ids in wanted.items():
        fixed(archive(cam), read(PRIOR / 'split.json')['hash'][cam])
        txt = raw(cam)
        for img in images(txt):
            if img['id'] in ids:
                key = str(img['id'])
                need(selected[key]['path'] == img['file_name'], 'image mismatch')
                output[key] = dict(zone=img['annotationsRectangle'], cars=[])
        for car in records(txt, ids):
            need(not car['iscrowd'] and car['category_id'] == 1 and min(car['bbox'][2:]) > 0,
                 'unsupported annotation')
            output[str(car['image_id'])]['cars'].append(car['bbox'] + [car.get('car_id'), car['area']])
        del txt
    need(set(output) == set(selected), 'missing annotations')
    if stage in ('test', 'train', 'dev'):
        need(output == read(SR / (stage + '-labels-private.json')), 'SR01 label mismatch')
    save(stage + '-reference-private.json', output, False)
    return output


def blank(keys):
    return Counter(dict.fromkeys(keys.split(), 0))
