"""Only weights.py is a download step. Predictions, crops, labels and training stay local."""
from hashlib import sha256, file_digest
from pathlib import Path
import sys
import os
import json
import platform
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPORT = BASE/'reports'/'parking-detector'
STORE = Path(os.getenv('PARKING_DETECTOR', Path(os.environ.get('LOCALAPPDATA', Path.home()))/'ParkingDetectorQuality')).resolve()
if any((p/'.git').exists() for p in [STORE,*STORE.parents]):
    raise ValueError('Keep private caches outside the checkout')
if not __debug__:
    raise RuntimeError('Assertions must remain enabled')
STORE.mkdir(exist_ok=True,parents=True)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',YOLO_CONFIG_DIR=str(STORE/'yolo'),
                  YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                  DO_NOT_TRACK='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')


def _offline(event, args):
    if event=='socket.connect':
        raise PermissionError('Direct detector research does not use network connections')


sys.addaudithook(_offline)

import numpy as np
import cv2 as cv
cv.setNumThreads(1)
SLOT = Path.home()/'OneDrive/Desktop/parking_slot_engine'
ROOT = Path(os.getenv('PARKING_METAPKLOT',SLOT/'user_data/datasets/metapklot_cnr/upstream_full'))
V8 = Path(os.getenv('PARKING_V8M',SLOT/'yolov8m.pt'))
V8_SHA = '5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'
NEW = STORE/'weights/yolo26m.pt'
RF_DIR = STORE/'weights/rf-detr-medium'
RF_SHA = 'e52098adc46969794fbdd16e0548a62b81ba0c0f4b14392676edba50be9a69f6'
METHODS = ('A','B','C','C960','D','E','F')
NAMES = dict(zip(METHODS, ('YOLOv8m','YOLO26m','RF-DETR 576','RF-DETR 960','PKLot','PKLot + 열화','PKLot + 열화·확대')))
SEED, EPOCHS, BATCH, HEIGHT, WIDTH = 20261214,6,8,544,960
SIZES = dict(pk_time=128,pk_camera=256,cnr=1420,ndis=259,epfl=726)
PRED = STORE/'predictions'
STUDY = STORE/'training'


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def checked(path, digest):
    if sha(path)!=digest:
        raise ValueError(f'Changed input {path.name}')
    return path


def hashes(*names):
    return {k:sha256((HERE/k).read_text(encoding='utf8').encode()).hexdigest() for k in names}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def encode(data,pretty=False):
    def convert(x):
        if isinstance(x,(np.generic,np.ndarray)):
            return x.tolist()
        raise TypeError(type(x))
    return json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2 if pretty else None,
                      separators=None if pretty else (',',':'),default=convert)


def save(path,data,pretty=False):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.writing')
    tmp.write_text(encode(data,pretty)+'\n',encoding='utf8',newline='\n')
    tmp.replace(path)
    return sha(path)


def pixel_id(image):
    assert image.ndim==3 and image.shape[-1]==3
    return sha256(np.ascontiguousarray(image)).hexdigest()


def pixels(raw):
    image=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)
    if image is None:
        raise OSError('Image decoding failed')
    return image


def env():
    import torch
    import ultralytics
    return dict(python=platform.python_version(),cv=cv.__version__,numpy=np.__version__,
                torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                ultralytics=ultralytics.__version__)


class Usage:
    """Windowed device samples. Allocator peaks are process-local, NVML values are not."""
    def __init__(self):
        import torch
        import psutil
        self.proc=psutil.Process()
        self.samples=[]
        self.nv=None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.handle=nv.nvmlDeviceGetHandleByIndex(0)
            self.nv=nv
        except Exception:
            self.nv=None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start=time.perf_counter()

    def sample(self):
        if self.nv:
            self.samples.append([self.nv.nvmlDeviceGetUtilizationRates(self.handle).gpu,
                                self.nv.nvmlDeviceGetMemoryInfo(self.handle).used/2**20])

    def finish(self):
        import torch
        torch.cuda.synchronize()
        return dict(seconds=time.perf_counter()-self.start,peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                    reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    peak_process_mib=self.proc.memory_info().peak_wset/2**20,
                    gpu_samples=len(self.samples),device_mean_percent=np.mean(self.samples,0)[0] if self.samples else None,
                    device_peak_mib=np.max(self.samples,0)[1] if self.samples else None)
