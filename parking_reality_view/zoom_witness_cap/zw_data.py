from pathlib import Path
import sys,os,hashlib,json
from collections import defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'density_head'))
from shared import inventory,group,LAB,SRC,sha,canonical,put,fixed,RAW,fetch,data_for,boxes_xyxy
from density_math import values,valid,hist
from data import WEIGHTS,save
import bridge as extra
from witness import boxes
ORIG=Path(os.environ.get('DHM01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingDensityHead20261218'))
STORE=Path(os.environ.get('ZWC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingZoomWitness20261218'))
OUT=ROOT/'reports/zoom-witness-cap'
GROUPS=('cam1','cam3','cam5','cam7','cam9','pucpr','ufpr04','day','night')
def read(p):return json.loads(p.read_bytes())
def split():
    rows=inventory();br=read(LAB/'bridge/images.json');po=defaultdict(list)
    for i,r in enumerate(rows):
        k=group(r)
        if k in GROUPS:po[k].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(br):po[r['source']].append((r['pixel'],i,str(r['key']),1))
    groups={}
    for g in GROUPS:
        a,b=(64,88) if g.startswith('cam') else (160,192) if g in ('pucpr','ufpr04') else (0,24)
        groups[g]=sorted(po[g])[a:b];assert len(groups[g])==b-a,(g,len(groups[g]))
    assert len({r[0] for v in groups.values() for r in v})==232
    return rows,br,groups
def getH(r):
    pixel,i,key,kind=r;z=read(LAB/('bridge/records' if kind else 'public')/(f'{i:04d}.json' if kind else f'{i:04d}-0.json'))
    assert z['index']==i and z['pixel']==pixel
    return boxes(z['result']['boxes'] if kind else z['out']['boxes']['H'])
def packet(g,j):return STORE/'results'/g/f'{j:03d}.json'
def seal(gr):
    h=hashlib.sha256()
    for g in GROUPS:
        for j,r in enumerate(gr[g]):
            a=packet(g,j).read_bytes();z=json.loads(a);assert z['pixel']==r[0] and len(z['M'])==9;h.update(hashlib.sha256(a).digest())
    return h.hexdigest()
