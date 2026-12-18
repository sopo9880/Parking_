from pathlib import Path
import hashlib,json,os,sys
from collections import defaultdict
from itertools import combinations
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/cycle-training';C=Path(os.environ['LOCALAPPDATA'])/'ParkingCycleTrainingCYT01';F=C.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode())
def train():
 assert sha(F)==PIN;q=np.loadtxt(F,usecols=(0,2,3,4,5,6));z=defaultdict(list)
 for c,j,x,y,w,h in q:
  f=int(j)-1
  if 0<=f<4050 and w>0 and h>0:z[int(c),f].append((x,y,w,h))
 return z
def truth():
 assert sha(F)==PIN;q=np.loadtxt(F,usecols=(0,1,2,5,6));z=defaultdict(set);full=defaultdict(set)
 for c,k,j,w,h in q:
  f=int(j)-1
  if 4950<=f<9000 and w>0 and h>0:
   c,k=int(c),int(k);full[c].add(k)
   if f%15==0:z[c,f//15].add(k)
 return z,full
