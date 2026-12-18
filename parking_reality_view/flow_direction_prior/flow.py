import numpy as np
from scipy.spatial import cKDTree
def historical(t,xy,tr,end):
 ids=np.argsort(tr,kind='stable');ss=np.split(ids,np.flatnonzero(np.diff(tr[ids]))+1);bank=[];queries=[]
 for ids in ss:
    if len(ids)<3:continue
    ix={int(t[i]):int(i) for i in ids}
    for i in ids:
        j=int(t[i])
        if j%5 or j<10 or j+10>end or j-5 not in ix or j-10 not in ix:continue
        a=xy[i]-xy[ix[j-5]];old=xy[ix[j-5]]-xy[ix[j-10]]
        if np.linalg.norm(a)<2:continue
        if j+10<end//2 and j+10 in ix:bank.append((j,int(tr[i]),xy[i],a,xy[ix[j+10]]-xy[i]))
        elif j>=end//2 and not j%10:queries.append((i,int(tr[i]),xy[i],a,old))
 return bank,queries
def solve(bank,questions):
 m=len(bank)
 if m:
    pp=np.array([b[2] for b in bank]);v=np.array([b[3] for b in bank]);h=np.array([b[4] for b in bank]);g=np.array([b[1] for b in bank]);s=np.linalg.norm(v,axis=1);tree=cKDTree(pp)
 out=[]
 for i,tr,p,a,old in questions:
    sp=np.linalg.norm(a);c=2*a;dv=a-old;acc=c+1.5*dv*min(1,sp/(2*max(np.linalg.norm(dv),1e-10)));near=[] if not m else tree.query_ball_point(p,60+1e-10);pool=[]
    for k in near:
        if g[k]==tr:continue
        theta=np.degrees(np.arccos(np.clip((a@v[k])/(sp*s[k]),-1,1)))
        if theta<=45+1e-9:pool.append((np.linalg.norm(pp[k]-p)/60+theta/45+abs(np.log(sp/s[k]))/2,k))
    seen=set();weighted=[];d=[]
    for val,k in sorted(pool):
        if g[k] in seen:continue
        seen.add(g[k]);weighted.append(h[k]*np.clip(sp/s[k],.5,2));d.append(np.exp(-val))
        if len(d)==8:break
    f=np.average(weighted,axis=0,weights=d) if len(d)>=2 else c.copy()
    out.append((i,len(d),np.stack((c,acc,f,(c+f)*.5))))
 return out
