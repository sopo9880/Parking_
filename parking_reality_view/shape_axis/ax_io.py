from pathlib import Path
import sys,os,json
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'bay_anchor'))
from anchor_data import inventory,group,LAB,unpack,features,data_for,reference,put,sha,canonical
from fit_predict import validate
from axis_math import *
DEV=('cam2','cam4','cam6','cam8','ufpr05');EV=('cam3','cam5','cam7','cam9','pucpr','ufpr04')
STORE=Path(os.environ.get('AXG01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingShapeAxis20261218'));OUT=ROOT/'reports/shape-axis'
def cohort():
    rows=inventory();pg=defaultdict(list)
    for i,r in enumerate(rows):
        g=group(r)
        if g in DEV+EV:pg[g].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(json.loads((LAB/'bridge/images.json').read_bytes())):pg[r['source']].append((r['pixel'],i,str(r['key']),1))
    gp={g:sorted(pg[g])[32:64] if g.startswith('cam') else sorted(pg[g])[64:112] for g in DEV+EV}
    assert sum(map(len,gp.values()))==len({r[0] for arr in gp.values() for r in arr})==400;return rows,gp
def inputs(row,rows):
    pix,i,key,kind=row
    if kind:
        z=json.loads((LAB/'bridge/records'/f'{i:04d}.json').read_bytes());v=z['result'];b,m=v['boxes'],v['H'];wh=[1280,720]
    else:
        z=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());v=z['out'];b,m=v['boxes']['H'],v['masks']['H'];wh=rows[i]['size']
    assert z['index']==i and z['pixel']==pix
    b=np.array(b,float).reshape(-1,4);xs=[];count=0
    for box,v in zip(b,m,strict=True):
        mask=unpack(v);s,an,f=pixels(mask);count+=f;x=features(box,(v[0],v[1],mask));xy=(box[:2]+box[2:])/(2*np.array(wh));xs.append(np.r_[x,s,an,xy])
    return b,np.asarray(xs).reshape(-1,19),count
def target(g,rs):return [data_for(g,rs,k)[0] for k in ('cars','spots')]
def path(g):return STORE/(g+'.json')
def digest():return sha(b''.join(path(g).read_bytes() for g in EV))

