import numpy as np
from functools import lru_cache
CHI=13.815510558
def groups(tr):
 i=np.argsort(tr,kind='stable');return np.split(i,np.flatnonzero(np.diff(tr[i]))+1)
def fit(t,x,rs,split):
 vals=[[],[]]
 for ix in rs:
    ix=ix[t[ix]<split];tt=t[ix];vv=x[ix]
    if len(ix)<2:continue
    for lag in (1,2):
        j=np.searchsorted(tt,tt+lag);i=np.flatnonzero(j<len(tt));i=i[tt[j[i]]==tt[i]+lag];vals[lag-1].append(abs(vv[j[i]]-vv[i]).ravel())
 v1,v2=[float((np.median(np.concatenate(a))/.67448975)**2) for a in vals];r=0. if v1<1e-14 else float(np.clip(v2/v1-1,0,.9));sig=float(max(.05,np.sqrt(v1/(2*(1-r)))));return sig,r
@lru_cache(maxsize=8192)
def coeff(ages,rho):
 a=np.array(ages,float);cov=rho**abs(a[:,None]-a[None,:]);X=np.column_stack((np.ones(len(a)),a));g=np.linalg.solve(cov,X);inv=np.linalg.inv(X.T@g);return (inv@g.T)[1],float(inv[1,1])
def test(t,x,sig,r):
 ages=tuple(map(int,t-t[-1]));w,var=coeff(ages,r);v=w@(x-x[-1]);return float(v@v/(sig*sig*var))
def choose(t,x,tr,end):
 rs=groups(tr);s,r=fit(t,x,rs,end//2);items=[]
 for ix in rs:
    ts=t[ix];ids=np.flatnonzero((ts>=end//2)&(ts%10==0)&(ts+10<=end))
    for j in ids:
        pp=ix[np.searchsorted(ts,ts[j]-10):j+1];tt=t[pp];l=tt[-1]-tt;strict=5 in l and 10 in l
        if not strict and (len(tt)<6 or l[0]<7):continue
        pts=x[pp];one=tt[-1]-5;where=np.searchsorted(tt,one)
        if tt[where]==one or where==0:back=pts[where]
        else:
            back=np.array([np.interp(one,tt,v) for v in pts.T])
        disp=float(np.linalg.norm(pts[-1]-back))
        if disp<2:continue
        si=test(tt,pts,s,0.);sc=test(tt,pts,s,r);items.append((int(ix[j]),disp,si,sc))
 arr=np.array(items,float).reshape(-1,4);row=arr[:,0].astype(int);out={k:v for k,v in zip('UFIC',[np.ones(len(row),bool),arr[:,1]>=5,arr[:,2]>=CHI,arr[:,3]>=CHI])};q=np.zeros(len(row),bool)
 for h in np.unique(t[row]):
    ix=np.flatnonzero(t[row]==h);take=int(out['C'][ix].sum());q[ix[np.lexsort((row[ix],-arr[ix,1]))[:take]]]=True
 out['Q']=q;return row,out,(s,r)
