import numpy as np
from collections import Counter
def medoids(dist):
 n=len(dist);assert dist.shape==(n,n) and n>=3;c=[0]
 while len(c)<3:
    near=dist[:,c].min(axis=1);near[c]=-1;c.append(int(np.argmax(near)))
 for _ in range(100):
    a=dist[:,c].argmin(axis=1);a[c]=np.arange(3);new=[]
    for j in range(3):
        members=np.flatnonzero(a==j);v=dist[np.ix_(members,members)].sum(axis=1);new.append(int(members[np.argmin(v)]))
    if new==c:break
    c=new
 else:raise RuntimeError('medoids did not converge')
 return a.tolist()
def links(a,triangle):
 v=np.asarray(a,bool);assert v.ndim==2 and np.array_equal(v,v.T) and not np.diag(v).any();b=v.astype(np.int16);return v & (b@b>0) if triangle else v.copy()
def cc(a):
 n=len(a);y=[-1]*n;seen=set();k=0
 for i in range(n):
    if i in seen:continue
    group={i};queue=[i];seen.add(i)
    while queue:
        j=queue.pop();new=set(map(int,np.flatnonzero(a[j])))-seen;seen.update(new);group.update(new);queue.extend(new)
    if len(group)>=3:
        for j in group:y[j]=k
        k+=1
 return y
def metrics(y,t,rare):
 n=len(t);groups={k:Counter(t[i] for i in range(n) if y[i]==k) for k in set(y) if k>=0};pairs=lambda x:x*(x-1)//2;truth=sum(pairs(n) for n in Counter(t).values());ok=sum(pairs(v) for cnt in groups.values() for v in cnt.values());false=sum(pairs(sum(c.values())) for c in groups.values())-ok
 return dict(n=n,source=len(set(t)),groups=len(groups),mixed=sum(len(c)>1 for c in groups.values()),covered=sum(i>=0 for i in y),truth=truth,correct=ok,false=false,rare=sum(pairs(c[rare]) for c in groups.values()) if rare is not None else 0)

