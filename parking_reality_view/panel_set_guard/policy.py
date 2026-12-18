import itertools
from collections import Counter
PERMS=tuple(itertools.permutations(range(3)))
def pick(rows):
 assert len(rows)==3 and all(len(q)==2 and len(q[1])==3 for q in rows);v=max(PERMS,key=lambda p:sum(row[1][s] for row,s in zip(rows,p)));l=[r[0] for r in rows];freq=Counter(l);g=[a if a>=0 and freq[a]==1 else -1 for a in l];e=g.copy()
 if e.count(-1)==1:e[e.index(-1)]=next(iter({0,1,2}-set(e)))
 return dict(F=list(v),L=l,G=g,E=e)
def stat(out,y,changed):
 known={v for v in y if v>=0};accepted=[v for v in out if v>=0];true={o for o,t in zip(out,y) if o>=0 and o==t};bad=sum(o>=0 and o!=t for o,t in zip(out,y));return dict(n=1,answered=len(accepted),wrong=bad,absent=len(set(accepted)-known),double=int(len(accepted)!=len(set(accepted))),all3=int(out==y and len(known)==3),atleast=int(bool(true)),unique=len(true),alltrue=int(true==known),outside=sum(o>=0 and t<0 for o,t in zip(out,y)),changed=int(out[changed]>=0 and out[changed]==y[changed]))

