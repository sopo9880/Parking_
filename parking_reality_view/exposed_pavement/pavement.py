import math
import numpy as np
def rect(box,h,w):
 x,y,r,d=box;cx=(x+r)*w/2;cy=(y+d)*h/2;rx=(r-x)*w*.2;ry=(d-y)*h*.2
 return max(0,math.floor(cx-rx)),max(0,math.floor(cy-ry)),min(w,math.ceil(cx+rx)),min(h,math.ceil(cy+ry))
def scores(raw,anchors):
 h,w=raw.shape;sv=np.isin(raw,[3,6]).astype('int32')-np.isin(raw,[20,80,83,102]).astype('int32');sat=np.pad(sv.cumsum(0).cumsum(1),[(1,0),(1,0)]);vv=[];mm=[]
 def mean(l,t,r,b):assert r>l and b>t;return float((sat[b,r]-sat[t,r]-sat[b,l]+sat[t,l])/((b-t)*(r-l)))
 for bb in anchors:
  l,t,r,b=rect(bb,h,w);vv.append(mean(l,t,r,b));mm.append(mean(w-r,t,w-l,b))
 return np.array(vv),np.array(mm)
def background(values,seen,days):
 v=np.asarray(values);s=np.asarray(seen,bool);days=np.array(days);base=np.zeros(v.shape[1]);eligible=0
 for j in range(v.shape[1]):
  ds=[np.median(v[(days==d)&s[:,j],j]) for d in sorted(set(days[s[:,j]]))]
  if len(ds)>=3:base[j]=np.median(ds);eligible+=1
 return base,eligible
def ranking(n,pool,v):
 assert n<=len(pool);return sorted(sorted(pool,key=lambda i:(-v[i],i))[:n])

