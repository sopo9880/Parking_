from pathlib import Path
from collections import defaultdict
from itertools import combinations
import json,hashlib,os
P=Path(__file__).resolve().parent;O=P.parent/'reports/sampling-headroom';C=Path(os.environ['LOCALAPPDATA'])/'ParkingSamplingHeadroomSHO01';F=C.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode())
def inputsets():
 assert sha(F)==PIN;box=defaultdict(set);full=defaultdict(set)
 for l in F.read_text().splitlines():
  if not l.strip() or l.lstrip().startswith('#'):continue
  c,k,fr,_,_,w,h=map(float,l.split()[:7]);j=int(fr)-1
  if w>0 and h>0 and 4950<=j<9000:
   c,k=int(c),int(k);full[c].add(k)
   if j%15==0:box[c,j//15].add(k)
 return full,box
def gates(rows):
 z=[t for t in rows if t['objective']=='P'];collect=lambda period,k:sum(t[k] for t in z if t['period']==period)
 delta=collect(8,'feasible')-collect(8,'fixed');return [all(t['certified'] for t in rows),collect(1,'feasible')<collect(1,'fixed')*1.01,collect(8,'feasible')>=collect(8,'fixed')*1.1,collect(8,'feasible')>=collect(8,'grid')*.9,delta>0 and 2*(collect(8,'best_cyclic')-collect(8,'fixed'))<delta,sum(t['feasible']>t['fixed'] for t in rows if t['period']==8 and t['objective']=='U')>=3]

