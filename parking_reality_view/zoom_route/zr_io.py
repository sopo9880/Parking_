from pathlib import Path
import sys,os,time
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'zoom_witness_cap'))
from zw_data import split,getH,packet,seal,extra,fixed,SRC,RAW,fetch,read,canonical,put,sha,WEIGHTS,GROUPS,STORE as OLD
from witness import screened,undo,boxes
from route_math import *
STORE=Path(os.environ.get('ZRO01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingZoomRoute20261218'));OUT=ROOT/'reports/zoom-route'
def path(g,j):return STORE/g/f'{j:03d}.json'

