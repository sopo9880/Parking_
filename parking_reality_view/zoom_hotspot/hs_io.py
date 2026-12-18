from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'zoom_route'))
from zr_io import getH,packet,seal,extra,fixed,SRC,RAW,fetch,read,canonical,put,sha,WEIGHTS,boxes,screened,undo,routes,split as zsplit,OLD as ZOLD
from witness import cores
from shared import split as dsplit,pp,seal as dhseal,STORE as DH
from hot_math import *
STORE=Path(os.environ.get('HSR01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingZoomHotspot20261218'));OUT=ROOT/'reports/zoom-hotspot';GROUPS=CAMS+('pucpr','ufpr04')
def cases():
 rows,br,z=zsplit();r2,b2,dh=dsplit();assert len(rows)==len(r2) and len(br)==len(b2)
 allz={r[0] for rs in z.values() for r in rs};tr={};te={};tm=lambda r:(r[2].split('/')[1],int(r[2].split('/')[2]))
 for g in GROUPS:
    seq=z[g];idx=sorted(range(len(seq)),key=lambda i:tm(seq[i]) if g in CAMS else seq[i][2])[:12 if g in CAMS else 16];tr[g]=idx
    te[g]=[i for i,r in enumerate(dh[g]) if tm(r)[0]>tm(seq[idx[-1]])[0]] if g in CAMS else list(range(len(dh[g])-48,len(dh[g])))
    assert all(dh[g][i][0] not in allz for i in te[g])
 assert sum(map(len,tr.values()))==92 and sum(map(len,te.values()))==173
 return rows,br,z,dh,tr,te
def route_bank(z,tr):
 res={}
 for g,idx in tr.items():
    arr=[]
    for i in idx:
        p=read(packet(g,i));assert p['pixel']==z[g][i][0];arr.append(np.bincount(ids(p['R'],p['shape']),minlength=4))
    res[g]=best(arr)
 return res
def dest(g,i):return STORE/g/f'{i:03d}.json'

