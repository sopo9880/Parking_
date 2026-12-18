from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'edge_profile_shift'))
from ep_io import inventory,SRC,RAW,image,refmask,make,canonical,put,read,sha,shift,foreground,tone
from landmark import *
from collections import defaultdict
STORE=Path(os.environ.get('SLK01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingStableLandmark20261218'));OUT=ROOT/'reports/stable-landmark'
def cohorts():
 rows=inventory();map0=defaultdict(lambda:defaultdict(list));uf=[]
 for i,r in enumerate(rows):
    if r['source']=='pk_camera':uf.append((r['key'],i))
    elif r['source']=='cnr':
        cam,day,tm=r['key'].split('/');map0[cam][day].append((int(tm),i))
 groups={}
 for cam in '23456789':
    d=map0[cam];dates=sorted(d);assert len(dates)==8;setup=[];evals=[];pair=[]
    for j,name in enumerate(dates):
        v=[q[1] for q in sorted(d[name])];n=len(v)
        if j<3:setup.extend(v[k] for k in [0,n//3,2*n//3,n-1])
        else:
            a=[v[k] for k in [n//4,n//2,3*n//4]];evals.extend(a);pair.append((a[0],a[-1]))
    assert len(set(evals))==15 and len(set(setup))==12;groups['cam'+cam]=(setup,evals,pair)
 uf=[i for key,i in sorted(uf)];assert len(uf)==256;groups['ufpr05']=(uf[:32],uf[32:96],[])
 for tr,te,pa in groups.values():assert len({rows[i]['pixel'] for i in tr+te})==len(tr)+len(te)
 return rows,groups

