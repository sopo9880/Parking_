"""Short motion-initiated trajectories. Stationary detections have no IDs."""
from collections import deque
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from flow import supported

W,H=864,486
MOTION_START_WIDTH=.075
PAUSE_WIDTH=.045
PARK_DWELL_TICKS=32
STALL_TICKS=44
OCCLUSION_TICKS=8
MAX_AGE_TICKS=300


@dataclass
class Box:
    rect: np.ndarray
    kind:int
    confidence:float
    color:np.ndarray

    @property
    def anchor(self):
        x,_,r,b=self.rect
        return np.array([(x+r)/2,b])

    @property
    def width(self):
        return max(14,self.rect[2]-self.rect[0])


@dataclass
class Episode:
    eid:int
    start:int
    last:int
    box:Box
    path:list
    motion_steps:deque=field(default_factory=lambda:deque(maxlen=12))
    last_moving:int=0
    first_visible_position:list|None=None
    stable_from:int|None=None
    turned:bool=False
    prev_heading:np.ndarray|None=None
    starts_at_edge:bool=False
    evidence_frames:int=1

    @property
    def edge(self):
        return outward_edges(self.box.rect)


def make_box(image,box,kind,conf):
    left,top,right,bottom=np.clip(np.asarray(box).astype(int),[0,0,0,0],[W,H,W,H])
    dx,dy=right-left,bottom-top
    patch=image[top+int(dy*.24):top+int(dy*.63),left+int(dx*.19):left+int(dx*.81)]
    weights=np.zeros(48,float)
    if patch.size:
        hsv=cv.cvtColor(patch,cv.COLOR_BGR2HSV)
        weights=cv.calcHist([hsv],[0,1],None,[12,4],[0,180,0,256]).ravel()
    return Box(np.asarray(box,float),int(kind),float(conf),weights/max(1,weights.sum()))


def iou(a,b):
    z=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=np.prod(z)
    return inter/max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)


def color_similarity(a,b):
    return float(np.sqrt(np.maximum(0,a*b)).sum())


def outward_edges(rect):
    l,t,r,b=rect
    return [s for s,test in (("left",l<=.035*W),("right",r>=.965*W),
                              ("top",t<=.035*H),("bottom",b>=.965*H)) if test]


def going_out(track):
    if len(track.motion_steps)<2:
        return False
    a,b=track.motion_steps[-2],track.motion_steps[-1]
    if b[0]-a[0]>4 or track.last-b[0]>4:
        return False
    dx,dy=(a[1]+b[1])/2
    return any(test for side,test in (("left",dx<-.06),("right",dx>.06),
                                     ("top",dy<-.06),("bottom",dy>.06)) if side in track.edge)


def normalized_change(before,after):
    return (after.anchor-before.anchor)/max(before.width,after.width)


def association(left,right):
    if not left or not right:
        return {}
    distances=np.full((len(left),len(right)),10.)
    for i,(previous,gap) in enumerate(left):
        for j,current in enumerate(right):
            center=float(np.linalg.norm(normalized_change(previous,current)))
            size_ratio=max(current.width,previous.width)/min(current.width,previous.width)
            similarity=color_similarity(previous.color,current.color)
            common=iou(previous.rect,current.rect)
            # A gap is still short and requires compatible appearance.
            if size_ratio>2.75 or center>min(1.2,.36+.16*gap) or (common<.18 and similarity<.68):
                continue
            distances[i,j]=center+.3*(1-common)+.3*(1-similarity)+.06*max(0,gap-1)
    return {i:j for i,j in zip(*linear_sum_assignment(distances)) if distances[i,j]<.97}


def signal(previous_gray,current_gray,box,before=None):
    if previous_gray is None:
        return 0.
    diff=current_gray.astype(np.int16)-previous_gray.astype(np.int16)
    diff=np.abs(diff-np.median(diff))
    l,t,r,b=box.rect.copy()
    if before is not None:
        l,t=np.minimum((l,t),before.rect[:2])
        r,b=np.maximum((r,b),before.rect[2:])
    y0,x0=max(0,int(t/4)),max(0,int(l/4))
    y1,x1=min(diff.shape[0],int(np.ceil(b/4))),min(diff.shape[1],int(np.ceil(r/4)))
    block=diff[y0:y1,x0:x1]
    return float((block>20).mean()) if block.size else 0.


class MotionTracker:
    def __init__(self,flow_guard=False):
        self.flow_guard=flow_guard
        self.reference=[]
        self.reference_t=-100
        self.active={}
        self.finished=[]
        self.next_id=1

    def close(self,episode,tick,outcome):
        payload={"id":episode.eid,"start_s":episode.start/2,"last_seen_s":episode.last/2,
                 "decision_s":tick/2,"outcome":outcome,
                 "starts_at_fov_edge":episode.starts_at_edge,"last_fov_edges":episode.edge,
                 "turn_or_reverse_seen":episode.turned,"evidence_frames":episode.evidence_frames,
                 "path":episode.path}
        self.finished.append(payload)
        del self.active[episode.eid]
        return payload

    def expire(self,tick):
        for t in list(self.active.values()):
            since=tick-t.last
            if since>OCCLUSION_TICKS:
                self.close(t,tick,"FOV_EXIT_CANDIDATE" if going_out(t) else "LOST_UNKNOWN")
            elif self.flow_guard and tick-t.last_moving>STALL_TICKS:
                self.close(t,tick,"STOPPED_UNKNOWN")
            elif tick-t.start>MAX_AGE_TICKS:
                self.close(t,tick,"EXPIRED_UNKNOWN")

    def has_recent_motion(self,tick):
        return any(tick-t.last_moving<5 for t in self.active.values())

    def update(self,tick,boxes,past_gray,gray):
        self.expire(tick)
        active=list(self.active.values())
        matched=association([(t.box,tick-t.last) for t in active],boxes)
        detained=set(matched.values())
        for i,j in matched.items():
            episode,current=active[i],boxes[j]
            self.extend(episode,tick,current,past_gray,gray)

        # The previous detections are anonymous and never survive for more
        # than one analysis interval. Only a witnessed displacement can birth.
        if tick-self.reference_t==1:
            free=[(j,b) for j,b in enumerate(boxes) if j not in detained]
            matches=association([(r,1) for r in self.reference],[b for _,b in free])
            for i,j in matches.items():
                previous=self.reference[i]
                index,current=free[j]
                vector=normalized_change(previous,current)
                if any(iou(previous.rect,t.box.rect)>.50 for t in active):
                    continue
                if np.linalg.norm(vector)<MOTION_START_WIDTH or signal(past_gray,gray,current,previous)<.09:
                    continue
                if float(np.linalg.norm(current.anchor-previous.anchor))<4:
                    continue
                if self.flow_guard and not supported(past_gray,gray,previous,current):
                    continue
                eid=self.next_id
                self.next_id+=1
                episode=Episode(eid,tick-1,tick,current,[
                    path_entry(tick-1,previous,"MOTION_ONSET"),path_entry(tick,current,"MOVING")],
                    last_moving=tick,first_visible_position=previous.anchor.tolist(),
                    starts_at_edge=bool(outward_edges(previous.rect)))
                episode.motion_steps.append((tick,vector))
                episode.prev_heading=vector
                self.active[eid]=episode
        self.reference=boxes
        self.reference_t=tick

    def extend(self,e,tick,current,past_gray,gray):
        first=e.box
        gap=tick-e.last
        vector=normalized_change(e.box,current)
        distance=float(np.linalg.norm(vector))
        has_pixels=signal(past_gray,gray,current,first)>=.06
        moving=distance>=MOTION_START_WIDTH and has_pixels
        if moving and self.flow_guard:
            moving=supported(past_gray,gray,first,current)
        stable=distance<PAUSE_WIDTH and gap<=3
        status="MOVING" if moving else "PAUSED" if stable else "TRANSITION_UNKNOWN"
        if moving:
            if e.prev_heading is not None and np.dot(e.prev_heading,vector)<0:
                e.turned=True
            e.prev_heading=vector
            e.motion_steps.append((tick,vector))
            e.last_moving=tick
            e.stable_from=None
        elif stable:
            if e.stable_from is None:
                e.stable_from=tick
        else:
            e.stable_from=None
        e.last,e.box=tick,current
        e.path.append(path_entry(tick,current,status))
        e.evidence_frames+=1
        if e.stable_from is None:
            return
        stationary=tick-e.stable_from
        moved=float(np.linalg.norm(current.anchor-np.asarray(e.first_visible_position)))>.15*current.width
        enough_ground=current.rect[3]<.96*H and current.rect[3]>.14*H and current.width>=24
        if stationary>=PARK_DWELL_TICKS and (e.turned or moved) and enough_ground:
            self.close(e,tick,"PARKED_CANDIDATE")
        elif stationary>=STALL_TICKS:
            self.close(e,tick,"STOPPED_UNKNOWN")


def path_entry(tick,body,status):
    return {"time_s":tick/2,"box":body.rect.tolist(),"state":status,
            "confidence":body.confidence}
