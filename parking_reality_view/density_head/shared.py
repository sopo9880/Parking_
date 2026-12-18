from pathlib import Path
import sys,os,json,hashlib
from collections import defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'bay_anchor'),str(ROOT/'observation_map')]
from anchor_data import data_for
from io_public import inventory,group,LAB,SRC,sha,canonical,put
from data import fixed,RAW,fetch
from geometry import boxes_xyxy
TRAIN=('ufpr05','cam2','cam4','cam6','cam8');EVAL=('cam1','cam3','cam5','cam7','cam9','pucpr','ufpr04')
STORE=Path(os.environ.get('DHM01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingDensityHead20261218'))
OUT=ROOT/'reports/density-head'
def split():
    rows=inventory();bridge=json.loads((LAB/'bridge/images.json').read_bytes());po=defaultdict(list)
    for i,r in enumerate(rows):
        g=group(r)
        if g in TRAIN+EVAL:po[g].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(bridge):po[r['source']].append((r['pixel'],i,str(r['key']),1))
    groups={}
    for g in TRAIN+EVAL:
        start,end=(0,96) if g=='ufpr05' else (0,48) if g in TRAIN else (32,64) if g.startswith('cam') else (64,160)
        groups[g]=sorted(po[g])[start:end];assert len(groups[g])==end-start,(g,len(groups[g]))
    assert sum(map(len,groups.values()))==640 and len({r[0] for rs in groups.values() for r in rs})==640
    return rows,bridge,groups
def pp(g,j):return STORE/'records'/g/f'{j:03d}.json'
def seal(groups):
    h=hashlib.sha256()
    for g in EVAL:
        for j,r in enumerate(groups[g]):
            b=pp(g,j).read_bytes();a=json.loads(b);assert r[0]==a['pixel'] and sorted(a['out'])==['A','M','P']
            h.update(hashlib.sha256(b).digest())
    return h.hexdigest()
