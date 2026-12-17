"""Rebuild the *public* evaluation directly from the public datasets, without the field archive.

--check-images reads image bytes and image inventory fields, not score fields.
--predict requires the exact models. Use an empty VM01_STORE outside the checkout.
"""
import argparse
import hashlib
import json
import tarfile
import zipfile

from data import LAB, META, NDIS, WEIGHTS, code, load, save, sha, require, fixed, cv2, np
from registry import NDIS_DIGEST, meta_paths, photosig


def ufpr05():
    with tarfile.open(meta_paths()[-1]) as t:
        member, = [m for m in t if m.isfile() and m.name.endswith('.json')]
        txt = t.extractfile(member).read().decode('utf-8')
    start = txt.index('[', txt.index('"images"'))
    images, _ = json.JSONDecoder().raw_decode(txt, start)
    images.sort(key=lambda r:(r['date'], r['time'], r['id']))
    # Identical deterministic frame spacing to parking_detector/pklot.py.
    for i in range(256):
        r = images[(2*i+1)*len(images)//512]
        p = (META/r['file_name']).resolve()
        require(p.is_relative_to(META.resolve()), 'dataset path')
        yield 'pk_camera', str(r['id']), p.read_bytes()


def cnr():
    files = []
    for cam in range(1, 10):
        for f in (META/f'CNRPark-EXT/camera{cam}').rglob('*.jpg'):
            date, hr, mn, sec = f.stem.split('_')
            require(int(sec) == 0, 'nonzero seconds')
            files.append((date, int(hr)*60+int(mn), cam, f))
    days = sorted(set(r[0] for r in files))
    require(len(days) == 23 and len(files) == 4073, 'CNR input pool changed')
    for day, minute, c, f in sorted(files):
        if day in days[-8:]:
            yield 'cnr', f'{c}/{day}/{minute}', f.read_bytes()


def pictures():
    yield from ufpr05()
    yield from cnr()
    with zipfile.ZipFile(fixed(NDIS, NDIS_DIGEST)) as z:
        for n in sorted(z.namelist()):
            if n.endswith('.jpg') and n.startswith(('train/imgs/', 'validation/imgs/')):
                yield 'ndis', n, z.read(n)


def decode(raw):
    x = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    require(x is not None and x.ndim == 3, 'decode failed')
    return x


def check_images():
    rows = []
    for ds, key, raw in pictures():
        x = decode(raw)
        rows.append(dict(source=ds, key=key, sha=hashlib.sha256(raw).hexdigest(),
                         pixel=hashlib.sha256(x).hexdigest(), size=list(x.shape[1::-1])))
    print(len(rows), 'input digest', photosig(rows), flush=True)
    return rows


def predict(rows):
    from run import start
    model, versions = start()
    meta = dict(public_only=True, images=photosig(rows), models={k:v[1] for k, v in WEIGHTS.items()},
                code=code(), versions=versions, replay=sha(__file__))
    save(LAB/'plan.json', meta, True)
    save(LAB/'public-images.json', rows)
    d = hashlib.sha256()
    for i, (r, (ds, key, raw)) in enumerate(zip(rows, pictures(), strict=True)):
        require((r['source'], r['key'], r['sha']) == (ds, key, hashlib.sha256(raw).hexdigest()),
                'image changed during run')
        path = LAB/'public'/f'{i:04d}-0.json'
        if not path.exists():
            save(path, dict(index=i, part=0, pixel=r['pixel'], out=model(decode(raw))))
        s = load(path)
        require((s['index'], s['part'], s['pixel']) == (i, 0, r['pixel']), 'wrong packet')
        d.update(bytes.fromhex(sha(path)))
        if (i+1) % 100 == 0:
            print(i+1, '/', len(rows), flush=True)
    require(code() == meta['code'], 'inference changed')
    seal = {'public':dict(n=len(rows), rows=d.hexdigest(), plan=sha(LAB/'plan.json'))}
    save(LAB/'lock.json', seal, True)
    print('public-only prediction seal:', sha(LAB/'lock.json'))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--check-images', action='store_true')
    g.add_argument('--predict', action='store_true')
    opts = parser.parse_args()
    data = check_images()
    if opts.predict:
        predict(data)
