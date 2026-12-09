"""Short-lived vehicle behavior evidence with explicit local and physical scopes."""
from collections import deque
from dataclasses import dataclass,field
import json
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from delta import Counter, Event, crossing

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
CFG=RULE["evidence"]
W,H=RULE["engine_size"]
POLICY_STATES=("FIRST_SEEN","MOVING","APPROACHING","PARKING_CANDIDATE","PARKED","DEPARTURE_CANDIDATE",
    "POSITION_LEFT","FOV_EXIT","SCOPE_ENTRY","SCOPE_EXIT","OCCLUDED","UNKNOWN")


def box_iou(a,b):
    w=max(0.,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h
    return w*h/max(1.,union)


def silhouette(row):
    out=np.zeros((H//2,W//2),np.uint8)
    p=np.asarray(row["polygon"],np.int32)
    if len(p)>=3:
        cv.fillPoly(out,[p],1)
    return out.astype(bool)


def center(row):
    a,b,c,d=row["box"]
    return ((a+c)/2,d)


def appearance(a,b):
    return dist(a["tone"],b["tone"])


def edge_direction(point,vel):
    x,y=point
    dx,dy=vel
    m=CFG["edge_margin_px"]
    checks=[(x<=m and dx<-8,"left"),(x>=W-m and dx>8,"right"),
            (y<=m and dy<-8,"top"),(y>=H-m and dy>8,"bottom")]
    return next((side for yes,side in checks if yes),None)


@dataclass
class Track:
    key:int
    row:dict
    first:float
    last:float
    state:str="FIRST_SEEN"
    samples:deque=field(default_factory=deque)
    resting_from:float|None=None
    parked:dict|None=None
    sent:set=field(default_factory=set)
    movement_votes:int=0
    clear_votes:int=0
    last_seen_mask:np.ndarray|None=None
    last_motion:tuple=(0.,0.)
    no_observation_logged:bool=False
    missing_state:str|None=None
    covered_recently:bool=False
    saw_motion:bool=False


class ShortEvidence:
    def __init__(self,camera,gates=(),counter=None,episode_prefix="local",gate_sources=None):
        self.camera=camera
        if gates and (gate_sources is None or any(g.key not in gate_sources for g in gates)):
            raise ValueError("A verified physical gate needs one authoritative camera")
        self.gates=tuple(g for g in gates if gate_sources[g.key]==camera)
        self.verified={g.key for g in gates}
        self.counter=counter if counter is not None else Counter(RULE["seed"])
        self.prefix=episode_prefix
        self.next=1
        self.tracks={}
        self.history=[]
        self.bg=np.zeros((H//2,W//2),np.float32)
        self.visible=np.zeros_like(self.bg)
        self.prev_t=None

    def emit(self,track,state,t,reason,layer="behavior",evidence=None):
        if track.state==state and state not in ("POSITION_LEFT","SCOPE_ENTRY","SCOPE_EXIT"):
            return
        track.state=state
        self.history.append({"time":round(t,3),"camera":self.camera,"local_episode":track.key,
            "state":state,"basis":reason,"layer":layer,
            "box":track.row["box"],"local_velocity":track.last_motion,"tone":track.row["tone"],
            "details":evidence or {}})

    @staticmethod
    def covered(anchor,detections,skip=None):
        return any(i!=skip and box_iou(anchor,r["box"])>=CFG["cover_iou"] for i,r in enumerate(detections))

    def match(self,t,rows):
        live=list(self.tracks.values())
        if not live or not rows:
            return {}
        cost=np.full((len(live),len(rows)),100.,dtype=float)
        for i,q in enumerate(live):
            dt=t-q.last
            if dt>CFG["match_max_gap_s"]:
                continue
            a=center(q.row)
            predict=np.array(a)+np.asarray(q.last_motion)*min(dt,.45)
            width=q.row["box"][2]-q.row["box"][0]
            radius=max(18,min(70,width*.48+45*dt))
            for j,r in enumerate(rows):
                dis=dist(predict,center(r))
                app=appearance(q.row,r)
                ov=box_iou(q.row["box"],r["box"])
                if r["clazz"]==q.row["clazz"] and dis<=radius and app<88 and (ov>.03 or dis<.58*radius):
                    cost[i,j]=.65*dis/radius+.25*(1-ov)+.10*app/88
        i,j=linear_sum_assignment(cost)
        return {live[x].key:y for x,y in zip(i,j,strict=True) if cost[x,y]<1.}

    def visible_departure(self,q,t,gray,rows,obscured,own):
        old=q.parked
        if old is None or obscured:
            q.clear_votes=0
            return
        self_overlap=own is not None and box_iou(old["box"],rows[own]["box"])>.12
        blocked=self_overlap or self.covered(old["box"],rows,own)
        p=old["mask"]
        if blocked or np.count_nonzero(p)<30:
            q.clear_votes=0
            if blocked:
                q.covered_recently=True
            return
        exposure=float(np.mean(np.abs(gray[p]-old["gray"][p])))
        mature=p&(old["visible"]>=CFG["background_min_s"])
        known=bool(np.count_nonzero(mature)>=np.count_nonzero(p)*.65)
        if known:
            prior=float(np.mean(np.abs(old["gray"][mature]-old["bg"][mature])))
            now=float(np.mean(np.abs(gray[mature]-old["bg"][mature])))
            background=prior>=CFG["background_prior_contrast_mae"] and now<=CFG["background_match_mae"]
        else:
            background=False
        traveled=own is not None and q.movement_votes>=2 and dist(old["point"],center(q.row))>=CFG["departure_displacement_px"]
        evidence=exposure>=CFG["background_prior_contrast_mae"] and (background or traveled)
        q.clear_votes=q.clear_votes+1 if evidence else 0
        if q.clear_votes>=CFG["empty_checks"]:
            self.emit(q,"POSITION_LEFT",t,"prior silhouette region visible; matched clean background or continuous observed displacement",
                "parking_position",{"learned_background_match":background,"continuous_displacement":traveled,
                                     "schema_crosses_lot_boundary":False,"prior_region_gray_change":exposure})
            q.parked=None
            q.clear_votes=0
            q.resting_from=None
            q.movement_votes=0

    def observed(self,q,row,t,gray,rows,idx,obscured):
        last=q.last
        q.row=row
        q.last=t
        q.samples.append((t,center(row)))
        while q.samples and t-q.samples[0][0]>3.0:
            q.samples.popleft()
        q.last_seen_mask=silhouette(row)
        q.no_observation_logged=False
        q.missing_state=None
        short=[u for u in q.samples if t-u[0]<=.8]
        if len(short)>=2:
            tt,pt=short[0]
            p=center(row)
            q.last_motion=((p[0]-pt[0])/max(.1,t-tt),(p[1]-pt[1])/max(.1,t-tt))
            span=dist(p,pt)
        else:
            span=0.
        moving=span>=CFG["motion_min_px"]
        q.movement_votes=q.movement_votes+1 if moving else 0
        q.saw_motion=q.saw_motion or moving
        if q.movement_votes>=3 and not obscured and not self.covered(row["box"],rows,idx):
            q.covered_recently=False
        if q.parked is not None:
            if moving or dist(q.parked["point"],center(row))>=CFG["departure_displacement_px"]*.75:
                self.emit(q,"DEPARTURE_CANDIDATE",t,"observed motion away from the prior parked silhouette")
            self.visible_departure(q,t,gray,rows,obscured,idx)
        elif moving:
            self.emit(q,"APPROACHING" if edge_direction(center(row),q.last_motion) else "MOVING",t,
                "current detections support a directed short trajectory")
            q.resting_from=None
        elif span<=CFG["max_park_motion_px"]:
            if q.resting_from is None or t-last>.8:
                q.resting_from=t
            dwell=t-q.resting_from
            if dwell>=CFG["park_dwell_s"] and not obscured:
                q.parked={"box":row["box"],"point":center(row),"mask":q.last_seen_mask,"gray":gray.copy(),
                    "bg":self.bg.copy(),"visible":self.visible.copy()}
                self.emit(q,"PARKED",t,"observed low-displacement dwell; confirmed stationary at this image position",
                    "parking_position",{"stationary_seconds":dwell,"observed_arrival":q.saw_motion})
            elif dwell>=CFG["approach_dwell_s"]:
                self.emit(q,"PARKING_CANDIDATE",t,"low displacement in a sequence of current observations")
        for gate in self.gates:
            crossing_direction=crossing(gate,[p for _,p in q.samples])
            if crossing_direction is None or (gate.key,crossing_direction) in q.sent:
                continue
            q.sent.add((gate.key,crossing_direction))
            ev=Event(round(t*30),gate.key,crossing_direction,f"{self.prefix}:{self.camera}:{q.key}","two_sided_crossing")
            accepted=self.counter.ingest(ev,self.verified)
            if accepted=="ACCEPTED":
                self.emit(q,"SCOPE_ENTRY" if crossing_direction=="IN" else "SCOPE_EXIT",t,
                    "two-sided crossing of independently verified boundary","verified_scope")

    def missing(self,q,t,gray,rows,obscured):
        age=t-q.last
        blocked=obscured or self.covered(q.row["box"],rows)
        if blocked:
            q.clear_votes=0
            q.covered_recently=True
            if q.missing_state!="OCCLUDED":
                self.emit(q,"OCCLUDED",t,"overlapping vehicle or low-visibility mask; vacancy unavailable")
                q.missing_state="OCCLUDED"
            return
        if q.parked is not None:
            self.visible_departure(q,t,gray,rows,obscured,None)
        early=q.samples[0][1] if len(q.samples)>=3 else center(q.row)
        side=edge_direction(center(q.row),q.last_motion)
        if (.35<=age<=CFG["fov_max_gap_s"] and side and not q.covered_recently
              and dist(early,center(q.row))>=CFG["fov_min_travel_px"] and "fov" not in q.sent):
            q.sent.add("fov")
            self.emit(q,"FOV_EXIT",t,"directed silhouette reached image edge before absence",
                "camera_fov",{"edge":side,"not_physical_exit":True})
        elif "fov" not in q.sent and q.state!="POSITION_LEFT" and not q.no_observation_logged:
            self.emit(q,"UNKNOWN",t,"absence without a verified departure")
            q.no_observation_logged=True

    def step(self,t,rows,gray,obscured=False):
        if self.prev_t is not None and t<=self.prev_t:
            raise ValueError("Samples must be strictly causal")
        dt=0. if self.prev_t is None else min(t-self.prev_t,.55)
        self.prev_t=t
        gray=gray.astype(np.float32)
        self.tracks={k:q for k,q in self.tracks.items() if t-q.first<CFG["max_track_history_s"] and t-q.last<=CFG["match_max_gap_s"]+.25}
        assigned=self.match(t,rows)
        for key,q in self.tracks.items():
            if key in assigned:
                idx=assigned[key]
                if t-q.last>.62:
                    q.samples.clear()
                    q.resting_from=None
                self.observed(q,rows[idx],t,gray,rows,idx,obscured)
            else:
                self.missing(q,t,gray,rows,obscured)
        occupied=set(assigned.values())
        for j,row in enumerate(rows):
            if j not in occupied:
                q=Track(self.next,row,t,t,state="UNKNOWN")
                self.next+=1
                q.last_seen_mask=silhouette(row)
                self.tracks[q.key]=q
                self.emit(q,"FIRST_SEEN",t,"first current observation; physical entry unconfirmed")
                q.samples.append((t,center(row)))
                q.resting_from=t
        mask=np.zeros_like(gray,dtype=bool)
        for row in rows:
            mask|=silhouette(row)
        for q in self.tracks.values():
            if q.parked:
                mask|=q.parked["mask"]
        if not obscured:
            use=~mask
            first=use&(self.visible<=0)
            self.bg[first]=gray[first]
            self.bg[use]=.98*self.bg[use]+.02*gray[use]
            self.visible[use]+=dt
        return [q.state for q in self.tracks.values()]
