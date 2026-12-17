"""SR01 immutable records. No network, source-media export or repository-local caches."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent/'reports'/'reveal-detector'
LAB = Path(os.getenv('SR_STORE', Path(os.getenv('LOCALAPPDATA', Path.home()))/'ParkingReveal20261217')).resolve()
META = Path(os.getenv('PARKING_METAPKLOT', Path.home()/'OneDrive/Desktop/parking_slot_engine/user_data/datasets/metapklot_cnr/upstream_full'))
IOROOT = Path(os.getenv('PARKING_DETECTOR', LAB.parent/'ParkingDetectorQuality'))
SLOT = Path(os.getenv('SR_SLOT', Path.home()/'OneDrive/Desktop/parking_slot_engine'))
HWEIGHT = Path(os.getenv('SR_SEG', SLOT/'user_data/autonomous_research/yolo26_detector_comparison_01/weights/yolo26m-seg.pt'))
H_SHA = '16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5'
I_SHA = 'b4c66de2c89f70e86fc7b3122c0c54d5a3f6817a7fc5a67dadfa1b16217abc63'
I_CFG = 'caea9915a714f02c45f1bc8504de47c093accee842327f562173d21d929b7714'
V8_SHA = '5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'
SEED = 121737
CODE = ('PROTOCOL_ko.md','common.py','inputs.py','network.py','fit.py')
PK = ('pucpr','ufpr04','ufpr05')
CNR = tuple('cnr-camera-'+str(i) for i in range(1,10))
CONDITIONS = (*PK,'cnr')


def require(ok, note):
    if not ok:
        raise ValueError(note)


require(__debug__, 'do not use -O')
require(not any((d/'.git').exists() for d in (LAB,*LAB.parents)), 'private store outside Git')
require(not LAB.is_relative_to(HERE.parent.parent), 'keep private outputs off the checkout')
os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', ULTRALYTICS_HUB='false',
                  YOLO_CONFIG_DIR=str(LAB/'settings'), HF_HUB_OFFLINE='1', DO_NOT_TRACK='1',
                  PARKING_DETECTOR=str(IOROOT), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='2')


def offline(event, args):
    if event=='socket.connect':
        raise PermissionError('local research only')


sys.addaudithook(offline)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fixed(path, digest):
    require(sha(path)==digest, 'checksum mismatch: '+path.name)
    return path


def code(paths=CODE):
    return {k:sha(HERE/k) for k in paths}


def dump(obj, pretty=False):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=None if pretty else (',', ':'), indent=2 if pretty else None)+'\n').encode()


def sig(buf):
    return hashlib.sha256(buf).hexdigest()


def chain(values):
    d = hashlib.sha256()
    for v in values:
        d.update(bytes.fromhex(v))
    return d.hexdigest()


def write(p, body):
    p = Path(p).resolve()
    require(p.is_relative_to(LAB), 'private output path')
    if p.exists():
        require(p.read_bytes()==body, 'refusing to replace '+p.name)
        return sig(body)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp-'+str(os.getpid()))
    with tmp.open('xb') as f:
        f.write(body)
    tmp.rename(p)
    return sig(body)


def save(p, value, pretty=False):
    return write(p, dump(value,pretty))


def read(p):
    return json.loads(Path(p).read_bytes())


def load_split():
    lock = read(LAB/'split.json')
    require(lock['code']==code(('common.py','inputs.py','PROTOCOL_ko.md')), 'input code changed')
    return read(fixed(LAB/'roster-private.json',lock['roster']))


def environment():
    import cv2, platform, torch, scipy, ultralytics, numpy
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA bf16 required')
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, numpy=numpy.__version__,
                opencv=cv2.__version__, python=platform.python_version(), scipy=scipy.__version__,
                gpu=torch.cuda.get_device_name(), ultralytics=ultralytics.__version__)


def image(row):
    import cv2, numpy as np
    p = (META/row['path']).resolve()
    require(p.is_relative_to(META.resolve()), 'image path')
    b = p.read_bytes()
    x = cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    require(x is not None and list(x.shape[1::-1])==row['size'], 'decode or dimensions')
    if 'pixel' in row:
        require(sig(b)==row['sha'] and sig(x)==row['pixel'], 'changed image')
    return b,x


def sample(values,n):
    require(n<=len(values), 'short list')
    return [values[(2*i+1)*len(values)//(2*n)] for i in range(n)]


def group(cam):
    return 'cnr' if cam in CNR else cam
