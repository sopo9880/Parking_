import math,numpy as np
def inp(ts,pts,i,j5,j10):
 d=pts[i]-pts[j5];s=np.linalg.norm(d);u=d/s;M=np.array([u,[-u[1],u[0]]]);jj=ts[i];first=np.searchsorted(ts,jj-10);st=ts[first:i+1];vals=pts[first:i+1];t0=np.arange(jj-10,jj+1,2);at=np.column_stack([np.interp(t0,st,col) for col in vals.T]);f=np.r_[(np.diff(at,axis=0)@M.T/s).reshape(-1),math.log1p(s),len(st)/11];C=2*d;dv=d-(pts[j5]-pts[j10]);A=C+1.5*dv*min(1,s/(2*max(np.linalg.norm(dv),1e-10)));return f,C,A,M,s
def model(xs,ys,ws):
 w=ws/ws.sum();mu=w@xs;sd=np.maximum(.05,np.sqrt(w@(xs-mu)**2));q=(xs-mu)/sd;yy=w@ys;gen=np.random.default_rng(1853);om=gen.normal(0,1/np.sqrt(xs.shape[1]),(xs.shape[1],128));ph=gen.uniform(0,2*np.pi,128);out=dict(mu=mu,sd=sd,yy=yy,om=om,ph=ph)
 for k,v in [('R',q),('K',np.column_stack((q,np.sqrt(2)*np.cos(q@om+ph))))]:
    mx=w@v;v=v-mx;out[k+'off']=mx;out[k]=np.linalg.solve(v.T@(w[:,None]*v)+.03*np.eye(v.shape[1]),v.T@(w[:,None]*(ys-yy)))
 return out
def predict(x,a,rot,s,w):
 z=(x-w['mu'])/w['sd'];res={}
 for k,feat in [('R',z),('K',np.r_[z,np.sqrt(2)*np.cos(z@w['om']+w['ph'])])]:
    delta=(feat-w[k+'off'])@w[k]+w['yy'];delta*=min(1,2/max(np.linalg.norm(delta),1e-10));res[k]=a+delta@rot*s
 return res
def mirror(x,y):
 x=x.copy();y=y.copy();x[:,1:10:2]*=-1;y[:,1]*=-1;return x,y
