import numpy as np
def gate(x):return np.where(x>=.5,1,np.where(x<=-.5,-1,0))
def budget(x,q):
 n=len(q);ids=np.arange(n);pos=np.lexsort((ids,-x))[:np.count_nonzero(q==1)];u=np.zeros(n,int);u[pos]=1;free=ids[u==0];neg=free[np.lexsort((free,x[free]))[:np.count_nonzero(q==-1)]];u[neg]=-1;return u
def andir(r,s,m):
 d=r[1]-r[0];k=gate(d-np.median(d));return dict(K=k,D=gate(d),A=(r[1]>=0).astype(int)-(r[0]>=0).astype(int),S=budget(s[1]-s[0],k),M=budget(m[1]-m[0],k))

