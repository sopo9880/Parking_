"""Five observed sets; this module never identifies vehicles."""
from collections import Counter
import cv2,numpy as np
PREF=(2,1,3)
def thumbnail(im):
    a=cv2.resize(im,(32,24),interpolation=cv2.INTER_AREA).astype(np.int32)
    return 2*a-np.rint(2*np.median(a,axis=(0,1))).astype(np.int32)
def choose(frames):
    a=[thumbnail(x) for x in frames];D=lambda i,j:int(np.abs(a[i]-a[j]).sum(dtype=np.int64))
    slopes={i:D(0,i)+D(i,4) for i in PREF};delta=D(0,4)
    k=max(PREF,key=lambda i:slopes[i]-delta);assert k==max(PREF,key=slopes.get)
    return k
def transitions(S,indices):
    t=[S[i] for i in indices]
    return (sum(len(b-a) for a,b in zip(t,t[1:])),sum(len(a-b) for a,b in zip(t,t[1:])))
def indicators(S,indices):
    gross=[0,0]
    for v in set.union(*S):
        x=tuple(int(v in S[i]) for i in indices)
        for a,b in zip(x,x[1:]):
            if a!=b:gross[int(a>b)]+=1
    return tuple(gross)
def tally(S,k):
    schedules={'N':(0,1,2,3,4),'E':(0,4),**{str(i):(0,i,4) for i in PREF}}
    t={j:transitions(S,v) for j,v in schedules.items()}
    for j,v in schedules.items():assert indicators(S,v)==t[j] and t[j][0]-t[j][1]==len(S[4])-len(S[0])
    opt=max(PREF,key=lambda i:sum(t[str(i)]));t.update(M=t['2'],X=t[str(k)],O=t[str(opt)])
    for a in PREF:assert all(u<=v<=w<=z for u,v,w,z in zip(t['E'],t[str(a)],t['O'],t['N']))
    return {m:[*v,int(v==t['N'])] for m,v in t.items()}
def eligible(items,roi):
    ids=[r.get('car_id') for r in items];cnt=Counter(v for v in ids if type(v) is int);a,b,c,d=roi;out=set()
    for v,r in zip(ids,items):
        x,y,w,h=r['bbox'];cx,cy=x+w/2,y+h/2
        if a<=cx<c and b<=cy<d:
            if type(v) is not int or v<=0 or cnt[v]!=1:return None
            out.add(v)
    return out

