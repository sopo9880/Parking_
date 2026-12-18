from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,canonical,put,SRC,RAW
from data import WEIGHTS,fixed,fetch
STORE=Path(os.environ.get('LLD01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingLowlightDetection20261218'));OUT=ROOT/'reports/lowlight-detection'
def sha(b):return hashlib.sha256(b).hexdigest()
def cohort():
    rows=inventory();gp={g:[] for g in ('day','night')}
    for i,r in enumerate(rows):
        if r['source']=='ndis':gp['day' if r['key'].startswith('train/') else 'night'].append(i)
    assert [len(x) for x in gp.values()]==[112,30];return rows,gp

