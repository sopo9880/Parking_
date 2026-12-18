from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'zoom_hotspot'))
from hs_io import cases,route_bank,cores,undo,screened,getH,CAMS,GROUPS,extra,fixed,SRC,RAW,fetch,read,canonical,put,sha,WEIGHTS,seal,ZOLD
from cor_math import *
STORE=Path(os.environ.get('HXC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingZoomCorroboration20261218'));OUT=ROOT/'reports/zoom-corroboration'
def cohort():
 rows,br,z,dh,tr,te=cases();ban={r[0] for rs in z.values() for r in rs}|{dh[g][i][0] for g,ids in te.items() for i in ids};groups={}
 for g in GROUPS:
    if g in CAMS:
        day=max(z[g][i][2].split('/')[1] for i in tr[g]);rs=sorted((r['pixel'],i,r['key'],0) for i,r in enumerate(rows) if r['source']=='cnr' and r['key'].startswith(g[3:]+'/') and r['key'].split('/')[1]>day and r['pixel'] not in ban)[:16]
    else:rs=dh[g][:48]
    assert not any(r[0] in ban for r in rs);groups[g]=rs
 assert len({r[0] for rs in groups.values() for r in rs})==176;return rows,br,z,tr,groups
def path(g,i):return STORE/g/f'{i:03d}.json'

