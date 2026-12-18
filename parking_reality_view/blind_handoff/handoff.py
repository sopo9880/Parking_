"""An idealised two-region relay. No identifiers enter the associator."""
import numpy as np
from collections import Counter
def events(raw,mid,width):
    # raw is 5 Hz. Event payload: time tick, side, transverse position and visible velocity only.
    exits={};ent={};truth={}
    zone=np.where(~np.isfinite(raw[:,:,0]),9,np.where(raw[:,:,0]<=mid-width/2,-1,np.where(raw[:,:,0]>=mid+width/2,1,0)))
    for car,q in enumerate(zone.T):
        ii=np.flatnonzero(q[:-1]!=q[1:])
        last=None
        for k in ii:
            a,b=int(q[k]),int(q[k+1])
            if a==9 or b==9:last=None;continue
            if a and a!=b:
                vv=None
                if k>=5 and all(q[k-5:k+1]==a):
                    dx,dy=raw[k,car]-raw[k-5,car];vv=(float(-a*dx),float(dy))
                key=(car,int(k),a);exits[key]=(int(k),a,float(raw[k,car,1]),vv);last=key
            if b and a!=b:
                key=(car,int(k+1),b);ent[key]=(int(k+1),b,float(raw[k+1,car,1]))
                if last is not None and last[2]==-b:truth[key]=last
                last=None
    # Independent: for every entrance walk backward in visible-state sequence to previous nonblind point (or cut).
    alt={}
    for key in ent:
        car,k,side=key;z=k-1
        while z>=0 and zone[z,car]==0:z-=1
        if z>=0 and zone[z,car]==-side:alt[key]=(car,z,-side)
    assert truth==alt and len(set(truth.values()))==len(truth)
    def strip(obj):
        idx=sorted(obj,key=lambda k:(obj[k][0],obj[k][1],obj[k][2],tuple(obj[k][3] or ()) if len(obj[k])>3 else ()))
        assert len(set(obj.values()))==len(obj),'identical observations require explicit tie handling'
        return [obj[k] for k in idx],{k:i for i,k in enumerate(idx)}
    xs,xi=strip(exits);ys,yi=strip(ent);return xs,ys,{yi[k]:xi[v] for k,v in truth.items()}
def infer(exits,entries,width,arm,tshift=0,dy=0):
    assert arm in ('T','D','V','U');used=set();chosen={};counts=[];ties=0
    for j,(tick,dest,y) in enumerate(entries):
        es=[(h,(tick+tshift-k)/5,lat,vel) for h,(k,side,lat,vel) in enumerate(exits) if side==-dest and 0<tick+tshift-k<=100]
        counts.append(len(es));rank=[]
        for h,t,lat,v in es:
            if h in used:continue
            vx,vy=v if v is not None else (2.,0.)
            cost=t if arm=='T' else abs(t-width/2) if arm=='D' else abs(t-width/max(.5,vx))+abs(y+dy-lat-vy*min(t,3))/3
            rank.append((cost,h))
        rank.sort()
        if not rank:continue
        if len(rank)>1 and abs(rank[0][0]-rank[1][0])<1.e-10:ties+=1
        if arm=='U' and (rank[0][0]>3 or len(rank)>1 and rank[1][0]-rank[0][0]<1):continue
        h=rank[0][1];chosen[j]=h;used.add(h)
    assert len(chosen)==len(set(chosen.values()));return chosen,counts,ties
def metrics(xs,ys,gt,width,arm,shift=0,dy=0):
    got,num,ties=infer(xs,ys,width,arm,shift,dy);tp={j for j,h in got.items() if gt.get(j)==h};hard={j for j,k in enumerate(num) if k>=2};pos=gt.keys()
    assert len(tp)==len(set(got.items())&set(gt.items()))
    return dict(exits=len(xs),entries=len(ys),truth=len(gt),pred=len(got),tp=len(tp),amb=len(hard),amb_true=len(hard&pos),amb_tp=len(hard&tp),amb_pred=len(hard&got.keys()),open_pred=len(got.keys()-pos),long=sum(ys[j][0]-xs[h][0]>100 for j,h in gt.items()),ties=ties)

