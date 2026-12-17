"""Direction references and episode matching. Never imported by motion.py."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from motion import STILL, UNSURE, FORWARD, REVERSE, METHODS
from corpus import load_scene


def reference(scene):
    data,nstatic,pins=load_scene(scene,True)
    clock=np.arange(0,len(data),5)
    count=data.shape[1]
    labels=np.full((len(clock),count+nstatic),STILL,np.int8)
    x=data[clock,:,:2]
    ref=labels[:,:count]
    ref[:]=np.where(np.isfinite(x[:,:,0]),3,4)   # 3 boundary/ambiguous, 4 absent
    t=clock[(clock>=5)&(clock+5<len(data))]
    d=(data[t+5,:,:2]-data[t-5,:,:2])/.4
    u=data[t,:,2]
    norm=np.linalg.norm(d,axis=2)
    dot=d[:,:,0]*np.cos(u)+d[:,:,1]*np.sin(u)
    eligible=np.isfinite(u)&np.isfinite(norm)
    active=eligible&(norm>=.4)&(np.abs(dot)>=np.cos(np.deg2rad(40))*norm)
    labels[t//5,:count]=np.where(active,np.where(dot<0,REVERSE,FORWARD),
                                 np.where(eligible&(norm<.15),STILL,ref[t//5]))
    return labels,count,pins


def events(t,key,col,mask,width=5):
    """Positive sets indexed by frame and actual observation, allowing one missed tick."""
    idx=np.flatnonzero(mask)
    if len(idx)<width:
        return []
    ix=idx[np.lexsort((t[idx],key[idx]))]
    breaks=1+np.flatnonzero((np.diff(t[ix])>2)|(np.diff(key[ix])!=0))
    out=[]
    for group in np.split(ix,breaks):
        if len(group)>=width:
            out.append((int(t[group[0]]),frozenset(zip(map(int,t[group]),map(int,col[group])))))
    return out


def match(reference,proposed,tau=.30):
    n,m=len(reference),len(proposed)
    if not n or not m:
        return {},np.zeros((n,m))
    iou=np.zeros((n,m))
    for j,(_,p) in enumerate(proposed):
        for i,(_,r) in enumerate(reference):
            common=len(r&p)
            if common:
                iou[i,j]=common/(len(p)+len(r)-common)
    ok=iou>=tau
    rr,cc=linear_sum_assignment((min(n,m)+1)*ok+iou*ok,maximize=True)
    return {int(i):int(j) for i,j in zip(rr,cc) if ok[i,j]},iou


def true_events(labels,width=5):
    t,k=np.nonzero(labels==REVERSE)
    return events(t,k,k,np.ones(len(k),bool),width)


def measure(labels,count,t,col,track,y,methods=METHODS,tau=.30):
    ref=true_events(labels)
    r=labels[t,col]
    if len(np.unique(t.astype(np.int64)*labels.shape[1]+col))!=len(t) or np.any(r==4):
        raise ValueError("misaligned observations")
    comp={}
    # Grouping risk: count adjacent observed detections assigned to the wrong car.
    ix=np.argsort(track,kind="stable")
    same=(np.diff(track[ix])==0)
    switches=int((same&(np.diff(col[ix])!=0)).sum())
    trackmap={(int(tt),int(c)):int(k) for tt,c,k in zip(t[r==REVERSE],col[r==REVERSE],track[r==REVERSE])}
    source=[]
    for _,e in ref:
        vals=[trackmap[v] for v in e if v in trackmap]
        source.append("missing" if len(vals)<5 else ("split" if len(set(vals))>1 else "whole"))
    histories=[]
    lengths=[]
    for start,e in ref:
        car=next(iter(e))[1]
        before=np.any(labels[:start,car]==FORWARD)
        after=np.any(labels[start:,car]==FORWARD)
        histories.append("prior" if before else ("later" if after else "none"))
        lengths.append("short" if len(e)<=10 else ("mid" if len(e)<=25 else "long"))
    for j,method in enumerate(methods):
        pred=y[:,j]
        neg=pred==REVERSE
        proposed=events(t,track,col,neg)
        paired,iou=match(ref,proposed,tau)
        fp=set(range(len(proposed)))-set(paired.values())
        reasons=dict(static=0,identity=0,fragment=0,forward=0,other=0)
        for h in fp:
            p=proposed[h][1]
            ids={c for _,c in p}
            if len(ids)>1:
                reasons["identity"]+=1
            elif min(ids)>=count:
                reasons["static"]+=1
            elif any(labels[q]==REVERSE for q in p):
                reasons["fragment"]+=1
            elif any(labels[q]==FORWARD for q in p):
                reasons["forward"]+=1
            else:
                reasons["other"]+=1
        delays=sorted(int(proposed[h][0]-ref[i][0]) for i,h in paired.items())
        by_source={tag:[sum(v==tag for v in source),sum(source[i]==tag for i in paired)]
                   for tag in ("missing","split","whole")}
        comp[method]=dict(hit=len(paired),pred=len(proposed),fp_class=reasons,
             mixed=sum(len({c for _,c in p})>1 for _,p in proposed),
             lag_hist=dict(sorted(Counter(str(q) for q in delays).items())),by_source=by_source,
             history={tag:[histories.count(tag),sum(histories[i]==tag for i in paired)]
                      for tag in ("prior","later","none")},
             duration={tag:[lengths.count(tag),sum(lengths[i]==tag for i in paired)]
                       for tag in ("short","mid","long")},
             strict_hits=len(match(ref,proposed,.50)[0]),
             samples={x:int(np.count_nonzero(neg&msk)) for x,msk in
              {"hit":r==REVERSE,"forward":r==FORWARD,"stationary":(r==STILL)&(col<count),
               "obstacle":col>=count,"ambiguous":r==3}.items()},
             unknown=int(np.sum(pred==UNSURE)),
             withheld=int(np.sum((r==REVERSE)&(pred==UNSURE))),
             suppressed=int(np.sum((r==REVERSE)&(pred==STILL))),
             false_forward=int(np.sum((r==REVERSE)&(pred==FORWARD))),
             in_episodes=sum(len(e) for _,e in proposed),
             missed_observations=int((labels==REVERSE).sum()-np.sum(r==REVERSE)))
    return dict(n=len(ref),links=int(same.sum()),switches=switches,
                tracks=int(len(np.unique(track))),observations=len(t),
                covered=int(np.sum(labels!=4)),rev=int((labels==REVERSE).sum()),
                fwd=int((labels==FORWARD).sum()),static=int((labels==0).sum()),
                uncertain=int((labels==3).sum()),cars=count,obstacles=labels.shape[1]-count,frames=len(labels),
                findings=comp)
