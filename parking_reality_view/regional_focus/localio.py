from pathlib import Path
import sys,os,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'stable_landmark'));from sl_io import cohorts,SRC,RAW
from data import WEIGHTS,fixed,fetch
from io_public import canonical,put
STORE=Path(os.environ.get('RFQ01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingRegionalFocus20261218'));OUT=ROOT/'reports/regional-focus'
def digest(b):return hashlib.sha256(b).hexdigest()
def loc(g,i):return STORE/g/(str(i)+'.json')

