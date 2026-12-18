import numpy as np,itertools
METHODS='EHPU';IJ=np.array(list(itertools.combinations(range(11),2)),int);I,J=IJ.T;LIMIT=.25*(J-I)/25;E=(I==0)&(J==10);H=np.isin(I,[0,5,10])&np.isin(J,[0,5,10]);EPS=1e-9
def windows(x):
 ids=np.arange(0,len(x)-10,10)[:,None]+np.arange(11);return ids[np.isfinite(x[ids]).all((1,2))]
def measure(y,r):
 delta=y[:,J]-y[:,I];dist=np.hypot(delta[:,:,0],delta[:,:,1]);v=dist-LIMIT;cut=2*r+EPS;res={k:v[:,q].max(axis=1)>c for k,q,c in [('E',E,cut),('H',H,cut),('P',np.ones(55,bool),cut),('U',np.ones(55,bool),EPS)]};assert np.all(~res['E']|res['H']) and np.all(~res['H']|res['P']) and np.all(~res['P']|res['U']);return res,v.max(1)
def actual(x):
 step=np.diff(x,axis=1);hi=np.hypot(step[:,:,0],step[:,:,1]).max(axis=1)>.25/25+EPS;allv=measure(x,0)[1];return hi,allv>=.08
def disk(n,rng):
 rad=.03*np.sqrt(rng.random(n));t=rng.uniform(0,2*np.pi,n);return rad[:,None]*np.c_[np.cos(t),np.sin(t)]
def independent(w,r):
 pairs=[]
 for a in range(11):
    for b in range(a+1,11):
        d=w[b]-w[a];d2=float(d@d);v=.25*(b-a)/25;pairs.append((a,b,d2>(v+2*r+EPS)**2,d2>(v+EPS)**2))
 return dict(E=any(q[2] for q in pairs if (q[0],q[1])==(0,10)),H=any(q[2] for q in pairs if q[0] in (0,5,10) and q[1] in (0,5,10)),P=any(q[2] for q in pairs),U=any(q[3] for q in pairs))

