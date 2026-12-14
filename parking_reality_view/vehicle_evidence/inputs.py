"""Offline public-image inputs only. Nothing underneath the field video or human ledger."""
import hashlib
import json
import os
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np

CODE = Path(__file__).resolve().parent
REPORT = CODE.parent / 'reports' / 'vehicle-evidence'
ROOT = Path(os.environ.get('PARKING_VEHICLE_EVIDENCE',
                           Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'ParkingVehicleEvidence'))
ROOT.mkdir(parents=True, exist_ok=True)
ZIP = ROOT / 'ndis_park.zip'
ARCHIVE_MD5 = '2825a2403794d233c278e2532d061359'
PREVIOUS = Path.home() / 'OneDrive' / 'Desktop' / 'parking_slot_engine'
CNR = Path(os.environ.get('PARKING_CNR_ROOT', PREVIOUS / 'user_data' / 'datasets' /
                          'metapklot_cnr' / 'upstream_full' / 'CNRPark-EXT'))
WEIGHTS = Path(os.environ.get('PARKING_V8M', PREVIOUS / 'yolov8m.pt'))
EXPECTED = '5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'
PARAMS = dict(imgsz=960, conf=.25, iou=.60, classes=[2, 3, 5, 7], device=0,
              quantize=16, batch=1, verbose=False, save=False)
NAMES = ('native', 'long864', 'long480', 'sum3', 'fullbox', 'common')
SPLITS = ('train', 'validation', 'test')
FROZEN = ('PROTOCOL_ko.md', 'inputs.py', 'registration.py', 'fuse.py', 'predict.py')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source_hashes():
    # Hash text with consistent newlines across Git checkouts.
    return {f: hashlib.sha256((CODE/f).read_text('utf8').encode()).hexdigest() for f in FROZEN}


def write_json(path, data):
    def convert(obj):
        if isinstance(obj, (np.generic, np.ndarray)):
            return obj.tolist()
        raise TypeError(type(obj))
    out = path.with_suffix('.writing')
    out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=convert)
                   + '\n', encoding='utf8', newline='\n')
    out.replace(path)


def read_json(path):
    return json.loads(path.read_text('utf8'))


def check_archive():
    with ZIP.open('rb') as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != ARCHIVE_MD5:
            raise ValueError('Use the original NDISPark 1.0 archive from Zenodo 6560823')


def decode(b):
    img = cv.imdecode(np.frombuffer(b, np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise ValueError('Cannot decode the image')
    return img


def photos():
    check_archive()
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(k for k in z.namelist() if k.endswith('.jpg'))
        if len(names) != len(set(names)) or [sum(n.startswith(sp+'/imgs/') for n in names)
                                             for sp in SPLITS] != [112, 30, 117]:
            raise ValueError('Expected exactly 259 photographs, 3 splits')
        for name in names:
            raw = z.read(name)
            yield name, raw, decode(raw)


def resize(im, size):
    h, w = im.shape[:2]
    x, y = round(w*size/max(h, w)), round(h*size/max(h, w))
    if (x, y) == (w, h):
        return im
    method = cv.INTER_AREA if max(h, w) > size else cv.INTER_LINEAR
    return cv.resize(im, (x, y), interpolation=method)


def panels(im, key, separate=False):
    """Acquisition simulator. Return three images and a separate scoring receipt.

    Only the first return value is given to the observation process. Camera serial
    numbers, source dimensions, crop bounds, transforms and labels are never inputs.
    """
    width = im.shape[1]
    seed = int.from_bytes(hashlib.sha256(('parking-1:'+key).encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    cuts = [(0, .60), (.24, .76), (.46, 1)]
    if separate:
        cuts = [(0, 1/3), (1/3, 2/3), (2/3, 1)]
    gains = rng.permutation([1., .85, 1.12])
    result, receipt = [], []
    for i, choice in enumerate(rng.permutation(3)):
        x1, x2 = [round(u*width) for u in cuts[choice]]
        crop = resize(im[:, x1:x2], 864)
        exposed = cv.convertScaleAbs(crop, alpha=float(gains[i]))
        ok, encoded = cv.imencode('.jpg', exposed, [cv.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError('JPEG codec failed')
        result.append(decode(encoded))
        receipt.append((x1, x2, crop.shape[1], crop.shape[0]))
    return result, receipt
