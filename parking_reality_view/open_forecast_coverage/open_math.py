import math,numpy as np
from functools import lru_cache
@lru_cache(None)
def future_operator(ages):
    t=np.asarray(ages,float)/5;X=np.column_stack((t,.5*t*t));return np.array([2.,2.])@np.linalg.solve(X.T@X+np.diag([0.,.25]),X.T)
def proxy(t,p):
    st=t-t[-1];vals=np.column_stack([np.interp(np.arange(-10,1),st,v) for v in p.T]);d=vals[-1]-vals[-6];s=np.linalg.norm(d)
    if s<2:return None
    u=d/s;R=np.stack((u,[-u[1],u[0]]));v=np.diff(vals[::2],axis=0);x=np.r_[(v@R.T/s).reshape(-1),math.log1p(s),len(st)/11];dv=d-(vals[-6]-vals[0]);a=2*d+1.5*dv*min(1,s/(2*max(1e-10,np.linalg.norm(dv))));return x,a,R,s
def gates(t):
    st=t-t[-1];strict=-10 in st and -5 in st;return strict,strict or len(t)>=6 and st[0]<=-7
