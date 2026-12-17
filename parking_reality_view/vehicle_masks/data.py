"""VM01: reproducible input inventory and sparse, lossless private prediction records."""
import base64
import hashlib
import json
import os
import zlib
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get('VM01_STORE', Path(os.environ.get('LOCALAPPDATA', '.'))/'ParkingVehicleMasks20261217')).resolve()
SLOT = Path(os.environ.get('VM01_SLOT', Path.home()/'OneDrive/Desktop/parking_slot_engine'))
PREV = Path(os.environ.get('VM01_INPUTS', LAB.parent/'ParkingDetectorQuality'))
META = Path(os.environ.get('VM01_META', SLOT/'user_data/datasets/metapklot_cnr/upstream_full'))
NDIS = Path(os.environ.get('VM01_NDIS', LAB.parent/'ParkingVehicleEvidence/ndis_park.zip'))
WEIGHTS = {
    'Y': (Path(os.environ.get('VM01_Y', SLOT/'user_data/autonomous_research/yolo26_detector_comparison_01/weights/yolo26m-seg.pt')),
          '16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5'),
    'V': (Path(os.environ.get('VM01_V', SLOT/'yolov8m-seg.pt')),
          '51fa7e5ef385efa6d5b1d8e31b73399be6ed5d7ca71bda4bd4b2794bb445c4f4'),
    'SAM': (Path(os.environ.get('VM01_SAM', LAB/'sam2.1_t.pt')),
            '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69')}
RAW = {'public': ('19a1e50107ba6fbc1fe7c8da1d5a055c030c56ea7262deeb2d4706f43f744cac',
                  '63f417e12d651538fedb5b8019e713650c2da102d72d59af0e88319b9efe03f8'),
       'site': ('a9691410f56f1c1dc5abbc4bb987fbe973a74c00d8e2698c1647bf7b606d0723',
                '6d841239cdd84bc0ac4333b5b7503d78495867ebe4cc5d68ffe28385693f6755')}
ARMS = 'RVYHSFNZCG'
LOCKED = ('PROTOCOL_ko.md', 'data.py', 'inference.py', 'run.py')


def require(test, why):
    if not test:
        raise ValueError(why)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fixed(path, digest):
    require(sha(path) == digest, 'SHA-256 mismatch: ' + path.name)
    return path


def read(p):
    return Path(p).read_text(encoding='utf-8-sig')


def load(p):
    return json.loads(read(p))


def save(p, obj, pretty=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      indent=2 if pretty else None, separators=None if pretty else (',', ':')) + '\n'
    if p.exists():
        require(p.read_bytes() == body.encode(), 'Refusing to replace: ' + p.name)
        return
    t = p.with_suffix('.partial-' + str(os.getpid()))
    with t.open('xb') as f:
        f.write(body.encode())
    t.rename(p)


def code():
    return {p: sha(HERE/p) for p in LOCKED}


def pack(mask, offset=(0, 0)):
    """A tight half-open rectangle and packed row-major bits; zero area is explicit."""
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if not w:
        return [0, 0, 0, 0, '']
    body = zlib.compress(np.packbits(mask[y:y+h, x:x+w]).tobytes(), 1)
    return [x + int(offset[0]), y + int(offset[1]), w, h, base64.b64encode(body).decode('ascii')]


def unpack(item):
    x, y, w, h, s = item
    if not w:
        require(item == [0, 0, 0, 0, ''], 'invalid empty mask')
        return np.zeros((0, 0), np.uint8)
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(s)), np.uint8),
                         count=w*h).reshape(h, w)


def canvas(item, shape):
    x, y, w, h = item[:4]
    m = np.zeros(shape, np.uint8)
    m[y:y+h, x:x+w] = unpack(item)
    return m


def source(kind):
    a, b = RAW[kind]
    binary = fixed(PREV/(kind+'-private.bin'), a)
    rows = load(fixed(PREV/(kind+'-private.json'), b))
    if kind == 'public':
        rows = [r for r in rows if r['source'] in ('pk_camera', 'cnr')
                or (r['source'] == 'ndis' and not r['key'].startswith('test/'))]
        require(len(rows) == 1818, 'public size')
    else:
        require(len(rows) == 166, 'site size')
    require(len(set((r['source'], r['key']) for r in rows)) == len(rows), 'duplicate key')
    return binary, rows


def fetch(f, row):
    f.seek(row['offset'])
    b = f.read(row['length'])
    if row['source'] == 'site':
        arr = np.frombuffer(b, np.uint8).reshape(3, 486, 864, 3)
        hashes = row['pixel']
    else:
        require(hashlib.sha256(b).hexdigest() == row['sha'], 'archive bytes')
        arr = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)]
        hashes = [row['pixel']]
    for im, digest in zip(arr, hashes, strict=True):
        require(hashlib.sha256(im).hexdigest() == digest, 'pixel hash')
        require(list(im.shape[1::-1]) == row['size'], 'shape')
        yield im
