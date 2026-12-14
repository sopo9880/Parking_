"""Shared paths and integrity checks. All image-level observations remain outside git."""
from hashlib import sha256
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.extend(str(BASE/p) for p in ['vehicle_evidence', 'view_witness', 'clock_geometry'])
from inputs import (PARAMS, CNR, EXPECTED, WEIGHTS, read_json, digest, write_json, panels, decode)

HOME = Path(os.environ.get('LOCALAPPDATA', Path.home()))
LAB = Path(os.environ.get('PARKING_PRESERVE', HOME/'ParkingPositionPreservation')).resolve()
CACHED = Path(os.environ.get('CLOCK_GEOMETRY', HOME/'ParkingClockGeometry'))
EPFL = Path(os.environ.get('PARKING_EPFL_ARCHIVE', HOME/'ParkingTemporalOverlap'))
METRICS = BASE/'reports'/'clock-geometry'/'metrics'
REPORT = BASE/'reports'/'position-preservation'
PUBLIC = ('cnr', 'epfl', 'ndis')
METHODS = ('A', 'B', 'C', 'D')


def prepare():
    if any((p/'.git').exists() for p in [LAB, *LAB.parents]):
        raise ValueError('Choose a private output location outside a git checkout')
    LAB.mkdir(parents=True, exist_ok=True)


def hashes(*names):
    return {n: sha256((HERE/n).read_text('utf8').encode()).hexdigest() for n in names}


def check(path, expected):
    if digest(path) != expected:
        raise ValueError('Input hash mismatch for '+path.name)
    return path


def parent_detector():
    ref = read_json(METRICS/'parking-detector.json')
    if ref['config'] != PARAMS or ref['sha_weights'] != EXPECTED or not ref['fp16']:
        raise ValueError('Unexpected original detector')
    return ref


def epfl_assets():
    img = EPFL/'public'/'epfl-images.zip'
    pred = EPFL/'epfl-detections-local.json'
    check(img, '10c46701adb4150f469ac74f4f7fde7b858f353cb4e8ee95d103cc0a4410b86a')
    check(pred, '5cb76e4966e0568cf2a08e4a01a12cc5d569b409bfcb97b2f296ca566fa74140')
    return img, pred
