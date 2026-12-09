"""Short single-camera tracklets with pixel evidence and explicit termination."""
from collections import Counter
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np


def center(box):
    return (box[:2]+box[2:])/2


def intersection(a,b):
    return np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()


def area(box):
    return np.maximum(0,box[2:]-box[:2]).prod()


def iou(a,b):
    overlap=intersection(a,b)
    return overlap/max(1.,area(a)+area(b)-overlap)


def bounds(box,image,inset=0):
    shift=inset*(box[2:]-box[:2])
    left,top=np.maximum(0,np.floor(box[:2]+shift)).astype(int)
    right,bottom=np.minimum(image.shape[::-1],np.ceil(box[2:]-shift)).astype(int)
    return left,top,right,bottom


def features(image,box,neighbors):
    x,y,r,b=bounds(box,image,.12)
    if r-x<7 or b-y<7:
        return None
    mask=np.zeros_like(image)
    mask[y:b,x:r]=255
    for other in neighbors:
        if iou(other,box)>.67:
            continue
        if intersection(other,box)>0:
            l,t,h,k=bounds(other,image)
            mask[t:k,l:h]=0
    mask[(image<14)|(image>237)]=0
    return cv.goodFeaturesToTrack(image,42,.018,4,mask=mask)


def border(box,shape):
    return bool((box[:2]<3).any() or (box[2:]>np.asarray(shape[::-1])-3).any())


def changed_pixels(before,after,box):
    x,y,r,b=bounds(box,after)
    if r<=x or b<=y:
        return 0.
    padding=12
    p,q,u,v=bounds(box+np.array([-padding,-padding,padding,padding]),after)
    delta=after[q:v,p:u].astype(np.int16)-before[q:v,p:u]
    roi=delta[y-q:b-q,x-p:r-p]
    surroundings=np.ones(delta.shape,dtype=bool)
    surroundings[y-q:b-q,x-p:r-p]=False
    noise=delta[surroundings]
    level=float(np.median(noise)) if len(noise) else 0.
    return float((np.abs(roi-level)>13).mean())


def transform(previous,current,points,box):
    """Require round-trip consistency, spread and one coherent local transform."""
    options=dict(winSize=(19,19),maxLevel=2)
    end,ok,_=cv.calcOpticalFlowPyrLK(previous,current,points,None,**options)
    if end is None:
        return None,"flow_lost"
    back,good,_=cv.calcOpticalFlowPyrLK(current,previous,end,None,**options)
    if back is None:
        return None,"flow_lost"
    keep=((ok.ravel()>0)&(good.ravel()>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<.85))
    if keep.sum()<6:
        return None,"flow_lost"
    start,end=points[keep,0],end[keep,0]
    matrix, inliers=cv.estimateAffinePartial2D(start,end,method=cv.RANSAC,ransacReprojThreshold=1.25)
    if matrix is None or inliers.sum()<6 or inliers.mean()<.68:
        return None,"incoherent"
    support=inliers.ravel().astype(bool)
    source=start[support]
    if (np.ptp(source,axis=0)<np.maximum(4,.18*(box[2:]-box[:2]))).any():
        return None,"concentrated"
    target=end[support]
    xy=matrix@np.r_[center(box),1.]
    scale=float(np.hypot(*matrix[:,0]))
    angle=abs(float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0]))))
    if not .85<=scale<=1.18 or angle>14 or np.linalg.norm(xy-center(box))>max(12,.38*(box[2]-box[0])):
        return None,"geometric_conflict"
    pad=(box[2:]-box[:2])*scale/2
    return (np.r_[xy-pad,xy+pad],target.reshape(-1,1,2)),None


def ranked(box,detections):
    targets=[]
    for j,other in enumerate(detections):
        w=max(12.,box[2]-box[0],other[2]-other[0])
        delta=np.linalg.norm(center(box)-center(other))/w
        overlap=iou(box,other)
        if delta<=.26 and overlap>=.40:
            targets.append((overlap-.5*delta,j))
    return sorted(targets,reverse=True)


@dataclass
class Track:
    seed_t: float
    box: np.ndarray
    last: float
    previous: np.ndarray
    points: np.ndarray | None
    last_detection: float
    last_motion: float
    motion_origin: np.ndarray
    observations: list = field(default_factory=list)
    flags: Counter = field(default_factory=Counter)
    reason: str | None = None

    @classmethod
    def open(cls,t,image,box,neighbors=()):
        track=cls(t,box.copy(),t,image,features(image,box,neighbors),t,t,center(box))
        track.observations.append((t,box.tolist(),"SEED"))
        if track.points is None or len(track.points)<6:
            track.reason="seed_texture"
        return track

    def try_flow(self,t,image,settings,occluders=()):
        if self.reason:
            return None
        if t-self.last>settings["max_retry_s"] or t-self.last_detection>settings["max_without_detection_s"]:
            self.reason="pixel_gap" if t-self.last>settings["max_retry_s"] else "detector_gap_limit"
            return None
        if t-self.last_motion>2.5:
            self.reason="motion_ended"
            return None
        if border(self.box,image.shape):
            self.flags["frame_clipping"]+=1
        if any(iou(other,self.box)<.66 and intersection(other,self.box)>.46*area(self.box)
               for other in occluders):
            self.flags["occlusion_risk"]+=1
            return None
        observed,failure=transform(self.previous,image,self.points,self.box)
        if observed is None:
            self.flags[failure]+=1
            return None
        box,points=observed
        motion=np.linalg.norm(center(box)-center(self.box))
        change=changed_pixels(self.previous,image,self.box) if motion>=1.0 else 0.
        if motion>=1.25 and change<.015:
            self.flags["weak_motion_region"]+=1
            return None
        return box,points

    def observe(self,t,image,proposal,reanchor,neighbors):
        box,points=proposal
        if reanchor is not None:
            refreshed=features(image,box,neighbors)
            if refreshed is not None and len(refreshed)>=6:
                points=refreshed
            # Detector confirms the position and refreshes points inside the flow box.
            # Its center never replaces the current pixel displacement.
            self.last_detection=t
        if np.linalg.norm(center(box)-self.motion_origin)>=max(3.,.045*(box[2]-box[0])):
            self.last_motion=t
            self.motion_origin=center(box)
        self.previous,self.box,self.points,self.last=image,box,points,t
        self.observations.append((t,box.tolist(),"PIXEL_AND_DETECTION" if reanchor is not None else "PIXEL"))


def step(tracks,t,image,detector,stationary,settings):
    claims={}
    motions={}
    for key,tr in tracks.items():
        proposal=tr.try_flow(t,image,settings,detector if detector is not None else ())
        if proposal is None:
            continue
        motions[key]=proposal
        if detector is None:
            continue
        viable=ranked(proposal[0],detector)
        if not viable:
            tr.flags["no_nearby_detection"]+=1
            continue
        score,j=viable[0]
        if len(viable)>1 and score-viable[1][0]<.10:
            tr.flags["competing_detections"]+=1
            continue
        if j in stationary.get(key,()):
            tr.flags["stationary_attachment_veto"]+=1
            continue
        claims[key]=j
    # Mutual ownership within the current camera frame, including camera-local seeds.
    counts=Counter(claims.values())
    for key,proposal in motions.items():
        j=claims.get(key)
        if j is not None and counts[j]>1:
            tracks[key].flags["competing_tracks"]+=1
            continue
        duplicate=sum(iou(proposal[0],other[0])>.67 for other in motions.values())
        if duplicate>1:
            tracks[key].flags["competing_tracks"]+=1
            continue
        tracks[key].observe(t,image,proposal,None if j is None else detector[j],
                            detector if detector is not None else ())
