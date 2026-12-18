"""Witness graph: no one erroneous timestamp can explain all violations."""
import numpy as np,itertools,math
from pathlib import Path
import sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'motion_witness'))
from witness import I,J,LIMIT,EPS,actual,disk,windows
KINDS=('P','N','D','C'); INC=np.array([(I==i)|(J==i) for i in range(11)],dtype='int16').T
def graph(y):
 z=y[:,I]-y[:,J];return np.hypot(z[:,:,0],z[:,:,1])>LIMIT+.06+EPS
def batch(g):
 d=g.astype('int16')@INC;k=g.sum(1);p=k>0;n=k>=2;c=k>d.max(1);dis=np.any(g&(k[:,None]>d[:,I]+d[:,J]-1),1);assert np.all(~dis|c) and np.all(~c|n) and np.all(~n|p);return dict(P=p,N=n,D=dis,C=c)
def exact(w):
 edges=[{i,j} for i,j in itertools.combinations(range(11),2) if math.dist(w[i],w[j])>.25*(j-i)/25+.06+EPS];return dict(P=bool(edges),N=len(edges)>=2,D=any(e.isdisjoint(f) for e,f in itertools.combinations(edges,2)),C=all(any(x not in e for e in edges) for x in range(11)))
def corrupted(y,rng):
 n=len(y);idx=np.arange(n);a=rng.integers(11,size=n);b=(a+1+rng.integers(10,size=n))%11;assert np.all(a!=b)
 def err():
    angle=rng.random(n)*2*np.pi;return rng.uniform(.30,.50,n)[:,None]*np.c_[np.cos(angle),np.sin(angle)]
 s=y.copy();s[idx,a]+=err();t=s.copy();t[idx,b]+=err();return s,t

