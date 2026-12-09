"""Time-expanded one-to-one detection graph with explicit publication clocks."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

PANEL=np.array([864.,486.])
LOW=np.array([216.,122.])


def centers(boxes):
    return (boxes[:,:2]+boxes[:,2:4])/2


def iou(a,b):
    hit=np.maximum(0,np.minimum(a[...,2:4],b[...,2:4])-np.maximum(a[...,:2],b[...,:2])).prod(axis=-1)
    size=lambda x:np.maximum(0,x[...,2:4]-x[...,:2]).prod(axis=-1)
    return hit/np.maximum(1,size(a)+size(b)-hit)


def extent(boxes):
    return np.maximum(15,boxes[:,2]-boxes[:,0])


def crop(gray,row,inset=.13):
    bounds=row[:4]*np.tile(LOW/PANEL,2)
    trim=(bounds[2:]-bounds[:2])*inset
    l,t=np.maximum(0,np.floor(bounds[:2]+trim)).astype(int)
    r,b=np.minimum(LOW,np.ceil(bounds[2:]-trim)).astype(int)
    return gray[t:b,l:r] if r>l and b>t else None


def descriptor(gray,row):
    view=crop(gray,row)
    if view is None or min(view.shape)<5:
        return np.zeros(24)
    out=cv.resize(view,(6,4),interpolation=cv.INTER_AREA).astype(float).ravel()
    out=out-out.mean()
    return out/max(10.,np.linalg.norm(out))


def flow(before,after,row):
    """Return genuine coherent interior motion in detector coordinates or None."""
    b=row[:4]*np.tile(LOW/PANEL,2)
    pad=(b[2:]-b[:2])*.18
    l,t=np.maximum(0,np.floor(b[:2]+pad)).astype(int)
    r,d=np.minimum(LOW,np.ceil(b[2:]-pad)).astype(int)
    if min(r-l,d-t)<7:
        return None
    mask=np.zeros(before.shape,np.uint8)
    mask[t:d,l:r]=255
    mask[(before<15)|(before>238)]=0
    original=cv.goodFeaturesToTrack(before,24,.025,3,mask=mask)
    if original is None or len(original)<5:
        return None
    params=dict(winSize=(15,15),maxLevel=2)
    nxt,ok,_=cv.calcOpticalFlowPyrLK(before,after,original,None,**params)
    if nxt is None:
        return None
    back,valid,_=cv.calcOpticalFlowPyrLK(after,before,nxt,None,**params)
    if back is None:
        return None
    good=(ok.ravel()>0)&(valid.ravel()>0)&(np.linalg.norm(back[:,0]-original[:,0],axis=1)<.9)
    if good.sum()<5:
        return None
    displacement=(nxt[:,0]-original[:,0])[good]
    typical=np.median(displacement,axis=0)
    agreeing=np.linalg.norm(displacement-typical,axis=1)<1.1
    if agreeing.sum()<5 or agreeing.mean()<.70 or np.linalg.norm(typical)<.8:
        return None
    return typical*PANEL/LOW


@dataclass
class Frame:
    t: float
    start: int
    boxes: np.ndarray
    xy: np.ndarray
    w: np.ndarray
    app: np.ndarray
    velocity: np.ndarray
    stationary: np.ndarray
    gray_index: int

    @property
    def ids(self):
        return np.arange(self.start,self.start+len(self.boxes))


def closest_motion(frame,past):
    if not len(frame.boxes) or not len(past.boxes):
        return
    dt=frame.t-past.t
    shift=frame.xy[:,None,:]-past.xy[None,:,:]
    norm=np.linalg.norm(shift,axis=2)/np.maximum(frame.w[:,None],past.w)
    score=norm+.24*(1-iou(frame.boxes[:,None,:4],past.boxes[None,:,:4]))
    score+=.15*(frame.boxes[:,None,5]!=past.boxes[None,:,5])
    for j in range(len(frame.boxes)):
        i=int(np.argmin(score[j]))
        if norm[j,i]<=.72 and score[j,i]-.04<=score[:,i].min():
            frame.velocity[j]=shift[j,i]/dt
        if norm[j,i]<=.07 and iou(frame.boxes[j,:4],past.boxes[i,:4])>=.66:
            frame.stationary[j]=True


def frame_features(raw,gray,camera,fps):
    frames=[]
    start=0
    recent_frames=round(.8*fps)
    for t,idx,rows in raw:
        boxes=np.asarray(rows[camera],dtype=float).reshape(-1,6)
        image=gray[idx,camera]
        app=np.stack([descriptor(image,row) for row in boxes]) if len(boxes) else np.empty((0,24))
        now=Frame(t,start,boxes,centers(boxes),extent(boxes),app,np.zeros((len(boxes),2)),
                  np.zeros(len(boxes),dtype=bool),idx)
        if len(frames)>=recent_frames:
            closest_motion(now,frames[-recent_frames])
        frames.append(now)
        start+=len(boxes)
    return frames


def make_edges(frames,gray,camera,fps,cfg):
    """Both variants share candidates built from only currently observable evidence."""
    incoming=[[] for _ in frames]
    diagnostics={"candidates":0,"flow_attempts":0,"flow_supported":0,"stationary_penalties":0,
                 "appearance_unavailable":0,"ambiguous_moving_edges":0}
    limit=int(cfg["max_gap_s"]*fps+1e-6)
    for k,current in enumerate(frames):
        if not len(current.boxes):
            continue
        first=max(0,k-limit)
        for older in frames[first:k]:
            if not len(older.boxes):
                continue
            dt=current.t-older.t
            shift=current.xy[None,:,:]-older.xy[:,None,:]
            scale=np.maximum(older.w[:,None],current.w)
            displacement=np.linalg.norm(shift,axis=2)/scale
            ratio=scale/np.minimum(older.w[:,None],current.w)
            overlap=iou(older.boxes[:,None,:4],current.boxes[None,:,:4])
            similar=older.app@current.app.T
            have_appearance=np.linalg.norm(older.app,axis=1)[:,None]*np.linalg.norm(current.app,axis=1)>=.25
            type_penalty=.10*(older.boxes[:,None,5]!=current.boxes[None,:,5])
            unavailable=np.where(have_appearance,np.maximum(0,1-similar),.35)
            base=1.-(.48*displacement+.29*(1-overlap)+.18*unavailable+type_penalty+.18*(dt-1/fps))
            base[(ratio>2.0)|(displacement>.20+1.03*dt)]=0
            past_motion=older.velocity*min(dt,.8)
            plausible=np.linalg.norm(shift-past_motion[:,None,:],axis=2)/scale
            motion_known=np.linalg.norm(older.velocity,axis=1)>=.17*older.w
            stationary_conflict=(motion_known[:,None]&current.stationary[None,:]&
                                 (displacement>.14)&(overlap<.74))
            plus=base-np.where(motion_known[:,None],.19*np.minimum(plausible,1.2),0)-.43*stationary_conflict
            for a in range(len(older.boxes)):
                possible=np.flatnonzero(base[a]>.34)
                if len(possible)==0:
                    continue
                ranked=possible[np.argsort(-base[a,possible])[:cfg["max_spatial_candidates"]]]
                moved=displacement[a,ranked]>.10
                # Use optical flow only on short moving links or close competitors.
                fix=None
                if (k>0 and dt<=.6 and moved.any() and
                    (len(ranked)>1 or motion_known[a]) and not older.stationary[a]):
                    diagnostics["flow_attempts"]+=1
                    fix=flow(gray[older.gray_index,camera],gray[current.gray_index,camera],older.boxes[a])
                    if fix is not None:
                        diagnostics["flow_supported"]+=1
                for b in ranked:
                    strength=float(plus[a,b])
                    if fix is not None:
                        residual=np.linalg.norm(fix-shift[a,b])/scale[a,b]
                        strength+=.11 if residual<=.20 else -.21*min(1.,residual)
                    others=np.delete(plus[a,ranked],np.flatnonzero(ranked==b))
                    rivals=np.delete(plus[:,b],a)
                    competing=max(others.max(initial=0),rivals.max(initial=0))
                    if moved[np.flatnonzero(ranked==b)[0]] and competing>=strength-.07:
                        diagnostics["ambiguous_moving_edges"]+=1
                        strength=0.
                    if stationary_conflict[a,b]:
                        diagnostics["stationary_penalties"]+=1
                    if not have_appearance[a,b]:
                        diagnostics["appearance_unavailable"]+=1
                    incoming[k].append((older.start+a,current.start+int(b),float(base[a,b]),strength))
        diagnostics["candidates"]+=len(incoming[k])
    return incoming,diagnostics


def assignment(edges):
    """Optional maximum-weight matching for sparse time-expanded source/target copies."""
    if not edges:
        return []
    a=np.array(edges,dtype=float)
    source,src=np.unique(a[:,0].astype(np.int64),return_inverse=True)
    target,dst=np.unique(a[:,1].astype(np.int64),return_inverse=True)
    n=len(source)
    costs=np.r_[5-a[:,2],np.full(n,5.)]
    matrix=coo_matrix((costs,(np.r_[src,np.arange(n)],np.r_[dst,len(target)+np.arange(n)])),
                      shape=(n,len(target)+n)).tocsr()
    rows,cols=min_weight_full_bipartite_matching(matrix)
    return [(int(source[i]),int(target[j])) for i,j in zip(rows,cols) if j<len(target)]


def fit(frames,incoming,fps,cfg,kind,state=None,save_state=None):
    times=np.concatenate([np.full(len(f.boxes),f.t) for f in frames])
    used_out,used_in=set(),set()
    result=[]
    first=0
    committed_until=float("-inf")
    if state:
        result=[tuple(row) for row in state["links"]]
        used_out={a for a,_,_ in result}
        used_in={b for _,b,_ in result}
        first=state["frame"]+1
        committed_until=state["committed_until"] if state.get("committed_until") is not None else float("-inf")
    method=2 if kind in ("immediate","window") else 3
    if kind=="offline":
        return [(a,b,frames[-1].t) for a,b in assignment(
            [(a,b,row[method]-.34) for tick in incoming for row in tick for a,b in [row[:2]]
             if row[method]>.34])]
    stride=round(cfg["window_stride_s"]*fps)
    lag=cfg["commit_lag_s"]
    for k in range(first,len(frames)):
        f=frames[k]
        final=k==len(frames)-1
        if kind=="immediate":
            decisions=assignment([(a,b,r[2]-.34) for r in incoming[k] for a,b in [r[:2]]
                                  if a not in used_out and b not in used_in and r[2]>.34])
        elif k%stride==0 or final:
            start=max(0,k-round((lag+cfg["max_gap_s"]+cfg["window_stride_s"])*fps))
            if final:
                commit=f.t
            else:
                commit=f.t-lag
            candidates=[(a,b,r[method]-.34) for batch in incoming[start:k+1] for r in batch for a,b in [r[:2]]
                        if times[a]>committed_until+1e-7 and a not in used_out and b not in used_in and r[method]>.34]
            decisions=[(a,b) for a,b in assignment(candidates) if times[a]<=commit+1e-7]
            committed_until=commit
        else:
            decisions=[]
        for a,b in decisions:
            if a in used_out or b in used_in or times[b]>f.t+1e-8:
                raise RuntimeError("Noncausal or competing graph assignment")
            result.append((a,b,f.t))
            used_out.add(a)
            used_in.add(b)
        # No origin with an unevaluated future window may be frozen at resume.
        if save_state is not None and (k%(60*fps)==0 or final):
            save_state({"frame":k,"links":result,"committed_until":committed_until if np.isfinite(committed_until) else None})
    return result


def indexed(frames):
    return [(k,j) for k,f in enumerate(frames) for j in range(len(f.boxes))]


def trajectories(frames,links):
    follow={a:(b,t) for a,b,t in links}
    reserved={b for _,b,_ in links}
    for i in sorted(follow.keys()-reserved):
        graph=[i]
        updates=[]
        while i in follow:
            i,clock=follow[i]
            graph.append(i)
            updates.append(clock)
        yield graph,updates
