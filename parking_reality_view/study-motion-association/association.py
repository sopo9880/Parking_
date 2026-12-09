"""Single-seed moving-vehicle association. Other detections remain anonymous."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"study-aisle-count"))
from motion import match
from prepare import box_iou

SCALE=np.array([216/864,122/486])
MAX_GAP=2.5
VARIANTS=("legacy","stationary_veto","prediction","prediction_flow","prediction_appearance","combined","bytetrack","botsort","botsort_appearance")


def center(box):
    return (np.asarray(box[:2])+box[2:4])/2


def width(box):
    return max(14,box[2]-box[0])


def crop_bounds(gray,box,inset):
    lo=np.asarray(box[:2],float)
    hi=np.asarray(box[2:4],float)
    trim=(hi-lo)*inset
    size=np.array(gray.shape[::-1])
    return np.rint(np.clip(np.stack((lo+trim,hi-trim))*SCALE,0,size)).astype(int)


def appearance(gray,box):
    (l,t),(r,b)=crop_bounds(gray,box,.15)
    image=gray[t:b,l:r]
    if not image.size or min(image.shape)<5 or image.std()<7:
        return None
    patch=cv.resize(image,(24,16),interpolation=cv.INTER_LINEAR).astype(np.float32)
    patch=(patch-patch.mean())/max(8,patch.std())
    resized=cv.resize(patch,(12,8),interpolation=cv.INTER_AREA).ravel()
    return resized/max(1,np.linalg.norm(resized))


def lk_projection(last,current,box):
    (l,t),(r,b)=crop_bounds(last,box,.13)
    if min(r-l,b-t)<5:
        return None
    mask=np.zeros_like(last)
    mask[t:b,l:r]=255
    corners=cv.goodFeaturesToTrack(last,maxCorners=36,qualityLevel=.02,minDistance=2,mask=mask)
    if corners is None or len(corners)<5:
        return None
    params={"winSize":(17,17),"maxLevel":3}
    dst,status,_=cv.calcOpticalFlowPyrLK(last,current,corners,None,**params)
    if dst is None:
        return None
    src,valid,_=cv.calcOpticalFlowPyrLK(current,last,dst,None,**params)
    if src is None:
        return None
    good=(status.ravel()>0)&(valid.ravel()>0)&(np.linalg.norm((src-corners)[:,0],axis=1)<1.25)
    if good.sum()<5:
        return None
    displacements=(dst-corners)[good,0]
    velocity=np.median(displacements,axis=0)
    agreement=np.linalg.norm(displacements-velocity,axis=1) <= 1.6
    if agreement.sum()<5 or agreement.mean()<.60:
        return None
    target=dst[good,0][agreement]/SCALE
    return np.median(displacements[agreement],axis=0)/SCALE,target


def flow_consistency(flow,candidate,previous):
    delta,points=flow
    lo,hi=np.asarray(candidate[:2]),np.asarray(candidate[2:4])
    pad=.12*(hi-lo)
    inside=((points>=lo-pad)&(points<=hi+pad)).all(axis=1).mean()
    residual=np.linalg.norm(center(candidate)-(center(previous)+delta))/width(candidate)
    return float(inside),float(residual)


def independently_stationary(box,refs,seen,before_seed=None):
    """Require two earlier spatial observations apart from the moving target."""
    witnesses=[]
    for t,detections in refs:
        subject=seen.get(t)
        for previous in detections:
            if box_iou(box,previous)<.62:
                continue
            if (subject is None and (before_seed is None or t>=before_seed)) or (subject is not None and box_iou(subject,previous)>.22):
                continue
            if np.linalg.norm(center(box)-center(previous)) <= max(6,.15*width(box)):
                witnesses.append(t)
                break
    return len(witnesses)>=2 and witnesses[-1]-witnesses[0]>=.18


class LocalEpisode:
    def __init__(self, method, fps):
        self.method=method
        self.fps=fps
        self.seen={}
        self.last=None
        self.previous=None
        self.refs=deque()
        self.descriptors=deque(maxlen=3)
        self.audit={}
        self.seeded_at=None

    def feed(self,t,boxes,gray,seed=None):
        memory=4.0 if self.method=="stationary_veto" else 1.25
        while self.refs and self.refs[0][0] < t-memory:
            past,_=self.refs.popleft()
            self.seen.pop(past,None)
        if seed is not None:
            if self.seeded_at is None:
                self.seeded_at=t
            j=seed
        elif self.last is None or t-self.last[0]>MAX_GAP:
            j=None
        elif self.method in {"legacy","stationary_veto"}:
            j=match([self.last[1]],boxes,min(.75,.33+1/self.fps)).get(0)
            if j is not None and self.method=="stationary_veto" and independently_stationary(
                    boxes[j],self.refs,self.seen,self.seeded_at):
                self.audit["parked_veto"]=self.audit.get("parked_veto",0)+1
                j=None
        else:
            j=self.associate(t,boxes,gray)

        self.seen[t]=None if j is None else boxes[j]
        if j is not None:
            self.previous=self.last
            self.last=(t,boxes[j],gray)
            if self.method in {"combined","prediction_appearance"}:
                reference=appearance(gray,boxes[j])
                if reference is not None:
                    self.descriptors.append(reference)
        self.refs.append((t,boxes))
        return j

    def associate(self,t,boxes,gray):
        stamp,old,last_gray=self.last
        dt=t-stamp
        velocity=np.zeros(2)
        if self.previous is not None:
            before,past,_=self.previous
            velocity=(center(old)-center(past))/max(.1,stamp-before)
        expected=center(old)+velocity*min(dt,.85)
        flow=lk_projection(last_gray,gray,old) if self.method in {"combined","prediction_flow"} and dt<=.75 else None
        ranked=[]
        for j,b in enumerate(boxes):
            span=max(width(old),width(b))
            shift=center(b)-center(old)
            norm=np.linalg.norm(shift)/span
            prediction_error=np.linalg.norm(center(b)-expected)/span
            if norm>min(1.30,.25+1.1*dt) or prediction_error>.34+.18*dt:
                continue
            ratio=max(width(old),width(b))/min(width(old),width(b))
            if ratio>2.55:
                continue
            parallel=np.dot(velocity,shift)
            reversing=parallel<0 and np.linalg.norm(velocity)*dt/span>.12 and norm>.13
            flow_support=False
            flow_cost=0
            if flow is not None:
                containment,residual=flow_consistency(flow,b,old)
                flow_support=containment>=.75 and residual<.26 and np.linalg.norm(flow[0])>=max(3,.04*span)
                if containment<.30 and residual>.25:
                    continue
                flow_cost=.30*(1-containment)+.15*min(residual,1)
            distance=.0
            if self.method in {"combined","prediction_appearance"} and self.descriptors:
                descriptor=appearance(gray,b)
                if descriptor is not None:
                    distance=min(1-float(descriptor @ vector) for vector in self.descriptors)
                    if distance>1.16 and not flow_support:
                        continue
            if self.method=="combined" and independently_stationary(b,self.refs,self.seen) and not flow_support:
                # A vehicle already visible separately cannot inherit the moving episode.
                self.audit["parked_veto"]=self.audit.get("parked_veto",0)+1
                continue
            cost=.75*prediction_error+.18*(1-box_iou(old,b))+flow_cost+.18*distance+.14*reversing
            ranked.append((cost,j))
        ranked.sort()
        if not ranked or ranked[0][0]>.62:
            return None
        if self.method=="combined" and len(ranked)>1 and ranked[1][0]-ranked[0][0]<.055:
            self.audit["ambiguous"]=self.audit.get("ambiguous",0)+1
            return None
        return ranked[0][1]


class ReferenceTracker:
    """Ultralytics trackers with only the seeded moving identity allowed to start."""
    def __init__(self,method,fps):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers import BYTETracker,BOTSORT
        self.box_class=Boxes
        args=SimpleNamespace(track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25,
            track_buffer=max(1,round(MAX_GAP*fps)),match_thresh=.8,fuse_score=False,
            gmc_method="sparseOptFlow",proximity_thresh=.5,appearance_thresh=.8,
            with_reid=False,model="auto")
        self.tracker=(BYTETracker if method=="bytetrack" else BOTSORT)(args)
        if method=="botsort_appearance":
            self.tracker.args.with_reid=True
            self.tracker.encoder=self.encode_detections
        self.identity=None
        self.audit={}

    @staticmethod
    def encode_detections(image,xywh):
        gray=cv.resize(cv.cvtColor(image,cv.COLOR_BGR2GRAY),(216,122))
        vectors=[]
        for x,y,w,h,*_ in xywh:
            desc=appearance(gray,np.array([x-w/2,y-h/2,x+w/2,y+h/2]))
            vectors.append(np.r_[desc,0] if desc is not None else np.r_[np.zeros(96),1])
        return vectors

    def feed(self,t,boxes,gray,seed=None):
        image=cv.cvtColor(cv.resize(gray,(864,486)),cv.COLOR_GRAY2BGR)
        if self.identity is None and seed is None:
            return None
        data=boxes if seed is None else boxes[seed:seed+1]
        hits=self.tracker.update(self.box_class(np.asarray(data,np.float32), image.shape[:2]),image)
        if self.identity is None and len(hits):
            self.identity=int(hits[0,4])
            self.tracker.args.new_track_thresh=1.01
        if seed is not None:
            return seed
        return next((int(hit[-1]) for hit in hits if int(hit[4])==self.identity),None)


def run_target(clip,seeds,method):
    tracker=(ReferenceTracker if method in {"bytetrack","botsort","botsort_appearance"} else LocalEpisode)(method,clip.fps)
    links=[]
    last_seed=max(seeds)
    for i,(t,boxes,gray) in enumerate(clip.frames):
        # The known seed observations initialize every method, and are excluded from scoring.
        if min(seeds) < i < last_seed and i not in seeds:
            incoming=np.empty((0,6),np.float32)
        else:
            incoming=boxes
        selected=tracker.feed(t,incoming,gray,seeds.get(i))
        links.append(int(selected) if i>last_seed and selected is not None else None)
    return links,tracker.audit
