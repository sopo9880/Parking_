from pathlib import Path
import os,sys,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'common_crop'));import cv_io as prev;from cv_math import prep_boxes,dims
from cv_io import split,fixed,SRC,RAW,fetch,canonical,put
STORE=Path(os.environ.get('TNE01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingTurnoverEvidence20261218'));OUT=ROOT/'reports/turnover-evidence'
def sha(x):return hashlib.sha256(x).hexdigest()

