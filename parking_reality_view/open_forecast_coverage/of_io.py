from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'kinematic_residual'))
from kr_io import load_scene,observe,fingerprint,MS,read,put,sha,TEST,STORE as KRF,path as krpath,predict
from open_math import *
STORE=Path(os.environ.get('OFC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingOpenForecastCoverage20261218'));OUT=ROOT/'reports/open-forecast-coverage'
def obs(s,n,arm):
 t,x,c=observe(s,n,arm,evaluation=True);old=read(MS/f'seal-{n:02}.json')['arms'][arm];assert fingerprint(t,x)==old['input']
 with np.load(MS/f'read-{n:02}-{arm}.npz') as v:tr=v['tr'];assert fingerprint(tr,v['sign'])==old['output']
 return t,x,c,tr
def path(n,k):return STORE/f'{n:02}-{k}.npz'
