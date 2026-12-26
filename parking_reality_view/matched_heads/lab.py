"""Only the private research PC holds pixels, checkpoints, poses and predictions."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HOME = Path(os.environ['LOCALAPPDATA'])
LAB = (HOME/'ParkingMatchedHeadsMHP01').resolve()
STORE = HOME/'ParkingDetectorQuality'
REPORT = ROOT/'reports/matched-heads'
if not __debug__ or any((p/'.git').exists() for p in (LAB, *LAB.parents)):
    raise RuntimeError('Use a private cache outside any repository with checks enabled.')
LAB.mkdir(exist_ok=True)
os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', DO_NOT_TRACK='1',
                  ULTRALYTICS_HUB='false', HF_HUB_OFFLINE='1', YOLO_CONFIG_DIR=str(LAB/'cfg'),
                  OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')


def offline(event, args):
    if event == 'socket.connect':
        raise PermissionError('Local measurements only')


sys.addaudithook(offline)
sys.path.insert(0, str(ROOT/'vehicle_masks'))
import data as vm
import numpy as np
import cv2 as cv

cv.setNumThreads(1)
N = 2461
HW = (486, 864)
NAMES = ('top_left', 'bottom_left', 'bottom_right')
ARMS = ('SE', 'SN', 'BE', 'BN')
MP = HOME/'ParkingHumanValidation/media'
MP_HASH = ('0c6bcad4c6ac84f9af5311a631ce7fca1e184914853e5abb4044a9dbbba20a83',
           'f8d9616d4d3dd492c8fa6b19b5670ce9231dbc099e8b468930871fceb3cd811e',
           'c22bdb45bad91dee523dbf5d73545d21926525b464bcd02fe91d0e58213a1225')
MODEL = {'S': vm.WEIGHTS['Y'], 'B': (STORE/'weights/yolo26m.pt',
         '401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7')}
sha = vm.sha
fixed = vm.fixed
read = vm.load


def write(path, obj):
    vm.save(path, obj, pretty=True)


def modules(files):
    return {s:sha(ROOT/s) for s in files}


def provenance():
    return modules(['matched_heads/'+s for s in
                    ('protocol.md', 'lab.py', 'prepare.py', 'predict.py', 'sensor.py')] +
                   ['vehicle_masks/data.py', 'sparse_readback/readback_core.py',
                    'snapshot_coherence/snap.py', 'integrated_observer/engine.py',
                    'study-aisle-count/motion.py', 'study-partial-count/native.py'])


def public_rows():
    _, rows = vm.source('public')
    more = [x for x in read(STORE/'public-private.json') if x['source']=='epfl']
    assert len(more) == 726
    return rows + more


def media_files():
    return [fixed(MP/(s+'.mp4'), h) for s,h in zip(NAMES, MP_HASH, strict=True)]


def panel_cache():
    raw = LAB/'raw.bgr'
    assert raw.stat().st_size == N * 3 * HW[0] * HW[1] * 3
    return np.memmap(raw, dtype='uint8', mode='r', shape=(N,3,*HW,3))


def logged_pairs(files):
    caps = [cv.VideoCapture(str(path)) for path in files]
    try:
        assert all(c.isOpened() and c.get(cv.CAP_PROP_FPS)==2 and
                   round(c.get(cv.CAP_PROP_FRAME_COUNT))==N for c in caps)
        for i in range(N):
            images = []
            for c in caps:
                ok, f = c.read()
                if not ok or f.shape != (*HW,3) or abs(c.get(cv.CAP_PROP_POS_MSEC)-i*500) > 60:
                    raise ValueError('Panel clock or size')
                images.append(f)
            yield i, images
        assert all(not c.read()[0] for c in caps)
    finally:
        for c in caps:
            c.release()
