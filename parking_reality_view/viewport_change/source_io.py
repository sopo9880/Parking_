from pathlib import Path
import sys,os,json,hashlib
from collections import defaultdict
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'observation_map'));from io_public import inventory,put,canonical,SRC,RAW
from data import fixed,fetch,WEIGHTS
STORE=Path(os.environ.get('VCD01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingViewportChange20261218'));OUT=ROOT/'reports/viewport-change'
def sha(b):return hashlib.sha256(b).hexdigest()
def cohort():
 rows=inventory();idx=defaultdict(lambda:defaultdict(list));gp={};skip={}
 for i,r in enumerate(rows):
    if r['source']!='cnr':continue
    c,d,t=r['key'].split('/');idx[c][d].append((int(t),i))
 for c in '23456789':
    pairs=[];bad=0
    for d in sorted(idx[c])[-5:]:
        v=sorted(idx[c][d]);assert len(v)>=4
        for k in (len(v)//4,3*len(v)//4):
            if not 0<v[k][0]-v[k-1][0]<=30:bad+=1;continue
            pairs.append((v[k-1][1],v[k][1]))
    gp['cam'+c]=pairs;skip['cam'+c]=bad
 return rows,gp,skip

