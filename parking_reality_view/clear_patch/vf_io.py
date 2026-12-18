from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'stable_landmark'))
from sl_io import cohorts,inventory,SRC,RAW,image,refmask,canonical,put,read,sha,layout,grid
from clear_math import *
STORE=Path(os.environ.get('VFL01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingClearPatch20261218'));OUT=ROOT/'reports/clear-patch'

