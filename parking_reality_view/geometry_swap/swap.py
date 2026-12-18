import numpy as np
from scipy.optimize import linear_sum_assignment
def pairs(src,tgt,cut):
 a=np.asarray(src,float).reshape(-1,4);b=np.asarray(tgt,float).reshape(-1,4)
 if not len(a) or not len(b):return {}
 w=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).prod(2);u=np.prod(a[:,2:]-a[:,:2],1)[:,None]+np.prod(b[:,2:]-b[:,:2],1)-w;v=w/np.maximum(u,1e-12);e=v>=cut;rr,cc=linear_sum_assignment(-np.where(e,min(v.shape)+1+v,0));return {int(i):int(j) for i,j in zip(rr,cc) if e[i,j]}
def alternatives(o,y,m):
 os=np.asarray(o,float).reshape(-1,4);ys=np.asarray(y,float).reshape(-1,4);ms=np.asarray(m,float).reshape(-1,4);assert len(ys)==len(ms);ix=pairs(os,ys,.3);out={'O':os,'X':os.copy(),'B':os.copy(),'M':os.copy(),'Y':ys}
 for i,j in ix.items():out['X'][i]=ys[j];out['B'][i]=(ys[j]+os[i])/2;out['M'][i]=ms[j]
 return out,ix
def envelope(mask,box):
 yy,xx=np.nonzero(mask);return (list(map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))),False) if len(xx) else (list(map(float,box)),True)

