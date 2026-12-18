from pathlib import Path
import os,hashlib,json
import numpy as np
from itertools import combinations
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;O=P.parent/'reports/sighting-budget';C=Path(os.environ['LOCALAPPDATA'])/'ParkingSightingBudgetSGB01';F=C.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def rms(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
def load(including_id=False):
 assert rms(F)==PIN;cols=(0,1,2,3,4,5,6) if including_id else (0,2,3,4,5,6)
 raw=np.loadtxt(F,usecols=cols);return raw[(raw[:,-2]>0)&(raw[:,-1]>0)]
def boxes():
 obs=defaultdict(list)
 for c,f,x,y,w,h in load():
  j=int(f)-1
  if j>=0 and j%15==0:obs[int(c),j//15].append((x,y,w,h))
 return obs
def gates(groups):
 Q=lambda g,a:groups[g][a]['seen_camera_ids'];gr=list(groups);s=lambda a:sum(Q(g,a) for g in gr)
 return [s('A')>=s('Q')*1.03,sum(Q(g,'A')>Q(g,'Q') for g in gr)>=3,s('A')>=s('V')*1.01,all(groups[g]['A']['seen_global_ids']>=groups[g]['Q']['seen_global_ids'] for g in gr),all((groups[g]['Q']['by_camera'][c]-v)/groups[g]['denominators']['per_camera'][c]<=.05 for g in gr for c,v in groups[g]['A']['by_camera'].items()),s('A')>s('D')]
