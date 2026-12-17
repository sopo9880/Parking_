"""Post-seal registry. Label-free detector code does not depend on this module."""
import hashlib
import json
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from data import LAB, NDIS, META, WEIGHTS, RAW, code, sha, fixed, load, require, source

PHOTO_DIGEST = '1ad9df9210f059f8999f00e42ef7902ab3c9b7be09d216087f3e2e8e757f5b45'
META_DIGEST = '91fbe734f6715a83ee3e0ab7b342bbd0b0fd9f916474655acaedaea74df2ab06'
NDIS_DIGEST = '87ca20dfe5e5a5659a9a41e03724fdc38eed050de6ed6742995955fc0bd785c0'


def photosig(rows):
    a = hashlib.sha256()
    for r in rows:
        a.update((json.dumps([r['source'], r['key'], r['size'], r['sha'], r['pixel']],
                             separators=(',', ':'))+'\n').encode())
    require(a.hexdigest() == PHOTO_DIGEST, 'public pixels not byte-identical')
    require(len({r['pixel'] for r in rows}) == len(rows) == 1818, 'duplicate photograph')
    return a.hexdigest()


def packets(rows, kind):
    for i, r in enumerate(rows):
        for j in range(3 if kind == 'site' else 1):
            yield i, j, r, LAB/kind/f'{i:04d}-{j}.json'


def locked():
    lock = load(LAB/'lock.json')
    plan = load(LAB/'plan.json')
    require(plan['code'] == code(), 'inference code changed')
    require(plan['models'] == {k: v[1] for k, v in WEIGHTS.items()}, 'weight seal')
    public_only = plan.get('public_only', False)
    require(set(lock) == ({'public'} if public_only else set(RAW)), 'ledger set')
    if not public_only:
        require(plan['raw'] == {k: list(v) for k, v in RAW.items()}, 'source seal')
    store = {}
    for kind, seal in lock.items():
        require(seal['plan'] == sha(LAB/'plan.json'), 'manifest hash')
        rows = load(LAB/'public-images.json') if public_only else source(kind)[1]
        if kind == 'public':
            photosig(rows)
        d = hashlib.sha256()
        n = 0
        for i, j, row, dst in packets(rows, kind):
            d.update(bytes.fromhex(sha(dst)))
            n += 1
        require(n == seal['n'] and d.hexdigest() == seal['rows'], 'prediction packet hash')
        store[kind] = rows
    return store


def open_packet(i, j, row, path):
    obj = load(path)
    expected = row['pixel'][j] if row['source'] == 'site' else row['pixel']
    require(obj['pixel'] == expected and obj['index'] == i and obj['part'] == j, 'packet key')
    return obj['out']


def meta_paths():
    base = META/'annotations/original/cars'
    paths = [base/f'CNRPark-EXT/cnr-camera-{c}_cars.tar.xz' for c in range(1, 10)]
    paths.append(base/'PKLot/ufpr05_cars.tar.xz')
    require(hashlib.sha256(b''.join(bytes.fromhex(sha(p)) for p in paths)).hexdigest() == META_DIGEST,
            'annotation archive changed')
    return paths


def meta_doc(path):
    with tarfile.open(path) as t:
        member, = [m for m in t if m.isfile() and m.name.endswith('.json')]
        return json.load(t.extractfile(member))


def get_refs(rows):
    """Only called after locked(). Never infer zero vehicles from a missing label record."""
    wanted = {(r['source'], r['key']):r for r in rows}
    refs = {}

    def add(doc, name, code):
        by_id = defaultdict(list)
        for a in doc['annotations']:
            require(not a.get('iscrowd'), 'crowd exclusion needed')
            by_id[a['image_id']].append(a)
        for r in doc['images']:
            if name == 'cnr':
                day, hh, mm, ss = Path(r['file_name']).stem.split('_')
                require(int(ss) == 0, 'nonzero seconds')
                key = f'{code}/{day}/{int(hh)*60+int(mm)}'
                block = day
                condition = 'cam'+str(code)
            elif name == 'pk_camera':
                key = str(r['id'])
                block = '-'.join(map(str, r['date']))
                condition = 'ufpr05'
            else:
                key = code+'/imgs/'+r['file_name']
                block = r['file_name'].split('_')[0]
                condition = 'day' if code == 'train' else 'night'
            k = name, key
            if k not in wanted:
                continue
            require(k not in refs, 'two labels for same image')
            require(wanted[k]['size'] == [r['width'], r['height']], 'label resolution')
            refs[k] = dict(items=by_id[r['id']], zone=r.get('annotationsRectangle'),
                           block=block, condition=condition)
    for i, p in enumerate(meta_paths(), 1):
        add(meta_doc(p), 'cnr' if i < 10 else 'pk_camera', i)
    with zipfile.ZipFile(fixed(NDIS, NDIS_DIGEST)) as z:
        add(json.loads(z.read('train/train_coco_annotations.json')), 'ndis', 'train')
        add(json.loads(z.read('validation/val_coco_annotations.json')), 'ndis', 'validation')
    missing = set(wanted)-set(refs)
    require(len(missing) == 13 and all(k[0] == 'cnr' for k in missing), 'unexpected annotation support')
    return refs
