from pathlib import Path
from collections import defaultdict
import sys,json,os,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'viewport_change'))
from source_io import cohort as previous,canonical,put,SRC,RAW,fixed,fetch,WEIGHTS
STORE=Path(os.environ.get('CVC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingCommonCrop20261218'));OUT=ROOT/'reports/common-crop'
def sha(b):return hashlib.sha256(b).hexdigest()
def split():
 rows,old,_=previous();ban={rows[i]['pixel'] for rs in old.values() for pp in rs for i in pp};gp={};used=set();skips={}
 for c in '23456789':
    dates=defaultdict(list);g='cam'+c
    for i,r in enumerate(rows):
        if r['source']=='cnr' and r['key'].startswith(c+'/'):
            _,date,t=r['key'].split('/');dates[date].append((int(t),i))
    assert len(dates)==8;ps=[];skip=0
    for day,v0 in sorted(dates.items()):
        v=sorted(v0);n=len(v)
        for target in(n//3,2*n//3):
            ks=[j for j in range(1,n) if 0<v[j][0]-v[j-1][0]<=30 and all(rows[v[t][1]]['pixel'] not in ban|used for t in (j-1,j))];
            if not ks:skip+=1;continue
            j=min(ks,key=lambda t:(abs(t-target),t));pp=(v[j-1][1],v[j][1]);used.update(rows[i]['pixel'] for i in pp);ps.append(pp)
    gp[g]=ps;skips[g]=skip
 assert not used&ban and len(used)==sum(len(v)*2 for v in gp.values());return rows,gp,skips,len(ban)

