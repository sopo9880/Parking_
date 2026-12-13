"""Local inputs and seals. No network, no user-provided masks or IDs."""
from hashlib import sha256
from pathlib import Path
import os
import json
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
LAB = Path(os.environ.get('PARKING_WITNESS',
        Path(os.getenv('LOCALAPPDATA', Path.home())) / 'ParkingViewWitness')).resolve()
PUBLIC = PROJECT / 'reports' / 'view-witness'
METRICS = PROJECT / 'reports' / 'clock-geometry' / 'metrics'
sys.path.append(str(PROJECT / 'clock_geometry'))


def prepare():
    if LAB.is_relative_to(PROJECT.parent) or any((p / '.git').exists() for p in (LAB, *LAB.parents)):
        raise ValueError('Choose a private output directory outside git')
    LAB.mkdir(exist_ok=True, parents=True)


def digest(file):
    h = sha256()
    with file.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def program(*names):
    h = sha256()
    for n in sorted(names):
        h.update(n.encode() + b'\x00' + (HERE / n).read_bytes().replace(b'\r\n',b'\n') + b'\x00')
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(file, data, *, compact=False, replace=False):
    if file.exists() and not replace:
        raise FileExistsError('Existing result. Use a new private folder.')
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False,
        indent=None if compact else 2, default=lambda r:r.tolist()) + '\n'
    tmp = file.with_suffix(file.suffix + '.tmp')
    tmp.write_bytes(raw.encode('utf-8'))
    os.replace(tmp, file)
    return digest(file)
