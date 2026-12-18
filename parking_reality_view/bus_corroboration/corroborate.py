import numpy as np
from collections import Counter
def iou(a,b):
 x,y,r,d=a;l,t,u,v=b;z=max(0,min(r,u)-max(x,l))*max(0,min(d,v)-max(y,t));den=(r-x)*(d-y)+(u-l)*(v-t)-z
 return z/den if den>0 else 0.
def novel(box,past,minframes=31):
 return sum(any(iou(box,b)>=.5 for b in frame) for frame in past)<minframes
def stats(alert,truth):
 return dict(tp=sum(bool(a and g) for a,g in zip(alert,truth)),fp=sum(bool(a and not g) for a,g in zip(alert,truth)),fn=sum(bool(g and not a) for a,g in zip(alert,truth)),tn=sum(bool(not a and not g) for a,g in zip(alert,truth)))
def f1(s):
 v=2*s['tp']+s['fp']+s['fn'];return (2*s['tp']/v) if v else 0.
def shifted(v,k):return (v[0].astype(int)+np.roll(v[1],k).astype(int)+np.roll(v[2],-k).astype(int))>=2
def tally(signals,votes):return np.asarray(signals,dtype=int).sum(axis=0)>=votes

