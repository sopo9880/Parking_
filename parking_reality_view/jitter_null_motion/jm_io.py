from pathlib import Path
import sys,os,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'open_forecast_coverage'))
from of_io import load_scene,obs,observe,MS,read,put,sha,TEST,path as oldpath,STORE as OLD
from noise_math import *
STORE=Path(os.environ.get('JNM01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingJitterNullMotion20261218'));OUT=ROOT/'reports/jitter-null-motion'
def path(n,k):return STORE/f'{n:02}-{k}.npz'
