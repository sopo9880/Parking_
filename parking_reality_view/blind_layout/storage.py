"""Files for the blinded layout experiment. Private files never belong in git."""
from pathlib import Path
from hashlib import sha256
import json
import os

SRC = Path(__file__).resolve().parent
LOCAL = Path(os.getenv('LOCALAPPDATA', str(Path.home())))
ROOT = Path(os.getenv('PARKING_BLIND_LAYOUT', str(LOCAL/'ParkingBlindLayout'))).resolve()
DLP = ROOT/'public-dlp'
PUBLIC = SRC.parent/'reports'/'blind-layout'
DYNAMIC = (1, 11, 21)
PARENT = '333b04b866d6fb4e619439974498ad148fec682a'


def private_dir():
    if ROOT.is_relative_to(SRC.parents[1]) or any((p/'.git').exists() for p in (ROOT, *ROOT.parents)):
        raise ValueError('Use a private data folder outside all repositories')
    ROOT.mkdir(parents=True, exist_ok=True)


def sha(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def code(*names):
    h = sha256()
    for name in sorted(names):
        h.update(name.encode()+b'\x00'+(SRC/name).read_bytes().replace(b'\r\n',b'\n')+b'\x00')
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+'.partial')
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    tmp.write_bytes(content.encode('utf-8'))
    os.replace(tmp, path)
    return sha(path)
