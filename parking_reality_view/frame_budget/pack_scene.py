"""Freeze prediction-only packets BEFORE opening annotations. Raw packets stay local."""
import sys,os,struct,base64,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'boundary_sketch'))
from corpus import public,mask
from codec import choose
from allocate import COST,LEVEL,solver,reference_value,priority
STORE=Path(os.environ.get('FB01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingFrameBudget20261218'))
OUT=ROOT/'reports'/'frame-budget'
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def which(row,g):
    if g.startswith('NDIS'):return 'held'
    if not g.startswith('cam') or int(row['pixel'][:8],16)%8!=0:return None
    return 'dev' if g=='cam1' else 'held'
def put(p,b):
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('existing unequal file '+p.name)
    else:p.write_bytes(b)
def build(items):
    opt=[];q=[];size=[];idx=[]
    for i,it in enumerate(items):
        x,y,w,h,_=it
        if w==0:opt.append([]);continue
        a=mask(it);rates=[];b=[]
        for k,c in zip(LEVEL,COST):
            mode,p,res=choose(a,k,(x,y));assert len(p)==c
            rates.append(round(1e6*res[mode]));b.append(base64.b64encode(p).decode('ascii'))
        q.append(rates);size.append(int(a.sum()));idx.append(i);opt.append(b)
    n=len(idx);cap=n*44;lo=n*44*4//5
    picks={'U':[1]*n,'S':priority(size,cap),'K':solver(q,cap),'S80':priority(size,lo),'R80':priority(size,lo,True),'K80':solver(q,lo)}
    for t,levels in picks.items():
        cap_=lo if t.endswith('80') else cap
        assert sum(COST[j] for j in levels)<=cap_
        if t in ('K','K80'):
            assert sum(row[j] for j,row in zip(levels,q))==reference_value(q,cap_)
    return dict(options=opt,nonempty=idx,choices=picks,cap=cap,cap80=lo,empty=len(items)-n)
def path(i):return STORE/f'packet-{i:04d}.json'
def seal(stage):
    STORE.mkdir(exist_ok=True,parents=True)
    hh=hashlib.sha256();count=Counter()
    for i,row,g,o in public():
        if which(row,g)!=stage:continue
        ans=build(o['masks']['Y']);ans['pixel']=row['pixel'];b=canonical(ans);put(path(i),b);hh.update(hashlib.sha256(b).digest())
        count[g]+=1
    result=dict(stage=stage,frames=count,digest=hh.hexdigest(),method='ordered SHA-256 of private source-only scene records')
    put(OUT/(stage+'-seal.json'),canonical(result)+b'\n');print(stage,count,hh.hexdigest(),flush=True)
if __name__=='__main__':seal(sys.argv[1])
