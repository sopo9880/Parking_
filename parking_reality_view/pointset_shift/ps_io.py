from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'flow_direction_prior'))
from fd_io import read,put,sha,load_scene,observe,fingerprint,TEST,MS
from shift_math import *
STORE=Path(os.environ.get('PSC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingPointsetShift20261218'));OUT=ROOT/'reports/pointset-shift'
def path(n):return STORE/f'{n:02}.npz'
def pairs(n):
 s=load_scene(n);t,x,c=observe(s,n,'N',evaluation=True);pin=read(MS/f'seal-{n:02}.json');assert pin['pins']==s.files and fingerprint(t,x)==pin['arms']['N']['input']
 tq,q,cq=observe(s,n,'Q',evaluation=True);ref=np.full_like(s.x,np.nan);ref[tq,cq]=q
 for j,h in enumerate(range(len(s.x)//2+5,len(s.x),35)):
    sl=[slice(*np.searchsorted(t,[v,v+1])) for v in (h-5,h)];a,b=x[sl[0]],x[sl[1]];ca,cb=c[sl[0]],c[sl[1]];ax=ref[h]-ref[h-5]
    dyn=np.linalg.norm(ax,axis=1)>=2;u=injected(n,h,j)
    yield h,j,a,b,ca,cb,ax,dyn,u

