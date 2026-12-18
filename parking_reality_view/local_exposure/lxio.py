import os,sys,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'change_direction'));import pcio as pc;ic=pc.ic
from exposure import *
D=Path(os.environ['LOCALAPPDATA'])/'ParkingLocalExposureLXC01';O=R/'reports/local-exposure';sha=ic.sha;dump=ic.dump
def hk(t):return hashlib.sha256(t.encode()).hexdigest()
def ts(a):h,m,s=a['time'];return 3600*h+60*m+s
def select(site):
 from collections import defaultdict
 nvp,old=pc.setup();_,ix,_=ic.backing();icfr=json.loads((ic.D/'frozen.json').read_bytes())[site]['new'];source=ic.order(ic.doc(site,'cars',True));sg=[r for r in ix if r['source']==site];cut=sorted({tuple(x['date']) for x in sg})[14];exc={str(q) for r in nvp[site] for q in r['id']}|{str(q['key']) for q in sg}|{str(r['uid']) for r in icfr};pool=defaultdict(list)
 for a,b in zip(source,source[1:]):
  d=tuple(a['date']);i,j=str(a['id']),str(b['id']);gap=ts(b)-ts(a)
  if d==tuple(b['date']) and d>cut and i not in exc and j not in exc and 180<=gap<=900:pool[d].append((hk(f'LXC01|{site}|{i}|{j}'),a,b))
 for d in pool:pool[d].sort(reverse=True,key=lambda z:z[0])
 days=sorted(pool,key=lambda d:hk(f'LXC01|{site}|{d}'));out=[];seen=set(exc)
 for step in range(3):
  for d in days:
   while pool[d]:
    _,a,b=pool[d].pop();i,j=str(a['id']),str(b['id'])
    if i in seen or j in seen:continue
    seen.update([i,j]);out.append(dict(id=[a['id'],b['id']],day=d,gap=ts(b)-ts(a)));break
   if len(out)==32:return out
 return out

