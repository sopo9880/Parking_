from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'flow_direction_prior'))
from fd_io import read,put,sha,load_scene,observe,fingerprint,TEST,MS,base,STORE as FD,path as oldpath
from kr_math import *
DEV=(1,2,10,11);OUT=ROOT/'reports/kinematic-residual';STORE=Path(os.environ.get('KRF01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingKinematicResidual20261218'))
def devbase(n):
 s=load_scene(n);t,x,_=observe(s,n,'N',evaluation=False);rec=read(MS/f'seal-{n:02}.json');assert rec['pins']==s.files and rec['arms']['N']['input']==fingerprint(t,x)
 with np.load(MS/f'read-{n:02}-N.npz') as q:tr=q['tr'];assert fingerprint(tr,q['sign'])==rec['arms']['N']['output']
 return t,x,tr
def stream(t,xy,tr,want=None):
 ix=np.argsort(tr,kind='stable');groups=np.split(ix,np.flatnonzero(np.diff(tr[ix]))+1)
 for rows in groups:
    if len(rows)<3:continue
    ts=t[rows];v=xy[rows];lut={int(j):i for i,j in enumerate(ts)}
    for i,jj in enumerate(ts):
        id0=int(rows[i])
        if (want is None and (jj%5 or jj+10 not in lut)) or (want is not None and id0 not in want):continue
        if jj-5 not in lut or jj-10 not in lut or np.linalg.norm(v[i]-v[lut[jj-5]])<2:continue
        f,c,a,r,s=inp(ts,v,i,lut[jj-5],lut[jj-10]);out=None if want is not None else (v[lut[jj+10]]-v[i]-a)@r.T/s
        yield id0,f,c,a,r,s,out
def path(n):return STORE/f'{n:02}.npz'
