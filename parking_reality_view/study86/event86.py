"""Camera-local causal presence tracking. Historical truth is never an input."""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np

from detect82 import iou
from frames82 import save
from observe83 import load
from replay84 import Evidence, rectangle

RULE=load(Path(__file__).with_name("protocol.json"))
T=RULE["thresholds"]


@dataclass
class Track:
    id: str
    box: list
    last: int
    first: int
    motion: str
    row: dict
    state: str="CONFIRMED_PRESENT"
    reason: str="current observation"
    patch: np.ndarray | None=None
    vacant_streak: int=0
    parked_tick: int | None=None
    park_completed: bool=False
    long_reported: bool=False
    evidence_frames: list=field(default_factory=list)
    last_event: str="FIRST_SEEN"
    gap: float=0.


class Presence:
    def __init__(self):
        self.tracks={}
        self.events=[]
        self.quality={}
        self.evidence=Evidence()

    def emit(self,t,v,kind,why):
        v.last_event=kind
        self.events.append({"tick":t,"id":v.id,"event":kind,"reason":why})

    @staticmethod
    def border(box):
        x1,y1,x2,y2=box
        return min(x1,480-x2,y1,270-y2)<=12

    def media_quality(self,t,track,image,rows):
        row=track.row
        a,b,c,d=rectangle(row["box"])
        if min(c-a,d-b)<16 or row["confidence"]<.50 or t-track.first<2:
            return
        if any(o["id"]!=track.id and iou(o["box"],track.box)>=.15 for o in rows):
            return
        if any(abs(t-q["tick"])<4 for q in track.evidence_frames):
            return
        patch=image[b:d,a:c]
        gray=cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
        edge=np.mean(np.abs(cv.Laplacian(gray,cv.CV_32F)))
        hsv=cv.cvtColor(patch,cv.COLOR_BGR2HSV)
        glare=float(((hsv[:,:,2]>=236)&(hsv[:,:,1]<50)).mean())
        score=float(row["confidence"]*min(1,(d-b)/42)*min(1,edge/22)*(1-glare))
        if score<.16:
            return
        feature={"tick":t,"quality":score,"class":row["class"],"rgb":np.median(patch.reshape(-1,3),axis=0).astype(int)[::-1].tolist(),
            "shape_edge_energy":float(edge),"heading":row["velocity_px_s"],"center":row["contact"],"box":row["box"]}
        track.evidence_frames=sorted([*track.evidence_frames,feature],key=lambda e:-e["quality"])[:3]
        self.quality[track.id]=track.evidence_frames

    def direct(self,t,row,image,current):
        key=row["id"]
        v=self.tracks.get(key)
        if v is not None and v.state=="DEPARTED":
            self.emit(t,v,"REAPPEARED_AFTER_LOCAL_DEPARTURE","base Local ID returned; current existence confirmed, identity continuity unverified")
            v=None
        if v is None:
            v=Track(key,row["box"],t,t,row["motion"],row)
            self.tracks[key]=v
            event="FOV_ENTRY_CANDIDATE" if self.border(v.box) and t>0 and v.motion=="MOVING" else "FIRST_SEEN"
            self.emit(t,v,event,"camera-local detection; persistence cannot establish lot entrance")
            if v.motion=="PARKED":
                v.parked_tick=t
        else:
            if t-v.last>1:
                self.emit(t,v,"REAPPEARED","same upstream Local ID observed after a gap")
            if row["motion"]=="MOVING" and v.motion!="MOVING":
                self.emit(t,v,"MOTION_STARTED","current track velocity")
                if v.parked_tick is not None:
                    self.emit(t,v,"PARK_POSITION_LEFT","observed motion after stationary dwell")
                v.parked_tick=None
                v.long_reported=False
                v.park_completed=False
            if row["motion"]=="PARKED" and v.motion!="PARKED":
                self.emit(t,v,"PARK_START_CANDIDATE","transition to upstream PARKED")
                v.parked_tick=t
            if v.parked_tick is not None and t-v.parked_tick>=4 and not v.park_completed:
                v.park_completed=True
                self.emit(t,v,"PARK_COMPLETE_CANDIDATE","two further seconds of stationary observations")
            if v.parked_tick is not None and t-v.parked_tick>=120 and not v.long_reported:
                self.emit(t,v,"LONG_STATIONARY","60 seconds recorded at one position")
                v.long_reported=True
            v.box=row["box"]
            v.row=row
            v.last=t
            v.motion=row["motion"]
            v.state="CONFIRMED_PRESENT"
            v.reason="current observation"
            v.vacant_streak=0
        a,b,c,d=rectangle(v.box)
        v.patch=self.evidence.gray[b:d,a:c].copy()
        self.media_quality(t,v,image,current)

    def step(self,t,current,image):
        self.evidence.begin(image,current)
        seen={v["id"] for v in current}
        for row in current:
            self.direct(t,row,image,current)
        for key,v in self.tracks.items():
            if key in seen or v.state=="DEPARTED" or t-v.last>150:
                continue
            age=t-v.last
            a,b,c,d=rectangle(v.box)
            glare=self.evidence.glare[b:d,a:c]
            blocked=any(iou(v.box,r["box"])>=T["occlusion_iou"] for r in current) or (glare.size and glare.mean()>.25)
            replacement=any(iou(v.box,r["box"])>=.65 and r["motion"]=="PARKED" for r in current)
            occupied_patch=self.evidence.clear_score(v.box,v.patch) if not blocked else None
            v.vacant_streak=v.vacant_streak+1 if occupied_patch else 0
            if replacement and v.motion=="PARKED" and age==2:
                self.emit(t,v,"REPLACEMENT_CANDIDATE","distinct local ID overlaps; rekey and vehicle replacement remain ambiguous")
            if v.vacant_streak>=T["empty_consecutive_frames"]:
                v.state="DEPARTED"
                scope="location only" if v.motion=="PARKED" else "last observed image region only"
                v.reason="compatible background revealed at "+scope
                self.emit(t,v,"VISIBLE_VACANCY",v.reason)
                continue
            brake=v.row["velocity_px_s"]
            push=((a<=12 and brake[0]<-8) or (c>=468 and brake[0]>8) or (b<=12 and brake[1]<-8) or (d>=258 and brake[1]>8))
            if push and v.motion=="MOVING" and age>=2 and age<=4 and not blocked:
                if v.last_event!="FOV_EXIT_CANDIDATE":
                    self.emit(t,v,"FOV_EXIT_CANDIDATE","last detected motion points outward; capture boundary only")
                v.state,v.reason="UNKNOWN","outward camera motion without a confirmed exit"
            elif blocked and age<=T["occluded_memory_ticks"]:
                if v.state!="OCCLUDED":
                    self.emit(t,v,"OCCLUSION_CANDIDATE","overlapping current detection or saturated pixels")
                v.state,v.reason="OCCLUDED","blocker or glare in last observed region"
            elif not replacement and not occupied_patch and age<=(T["parked_memory_ticks"] if v.motion=="PARKED" else T["moving_memory_ticks"]):
                current_patch=self.evidence.gray[b:d,a:c].astype(np.float32)
                same=(v.patch is not None and v.patch.shape==current_patch.shape and current_patch.size
                      and float(np.mean(np.abs(current_patch-v.patch)))<13)
                if same:
                    v.state,v.reason="ESTIMATED_PRESENT","last-image appearance matches; no current detection"
                else:
                    v.state,v.reason="UNKNOWN","no positive current appearance evidence"
            else:
                v.state,v.reason="UNKNOWN","insufficient current evidence"
            v.gap=age/2
        self.evidence.finish()
        base={"observed":[],"estimated":[],"unknown":[],"exit_candidates":[]}
        for v in self.tracks.values():
            if t-v.last>150:
                continue
            age=t-v.last
            horizon=T["parked_memory_ticks"] if v.motion=="PARKED" else T["moving_memory_ticks"]
            support=v.row["confidence"] if v.state=="CONFIRMED_PRESENT" else (
                float(v.row["confidence"]*max(0.,1-age/(horizon+1))) if v.state=="ESTIMATED_PRESENT" else None)
            payload=v.row|{"presence":v.state,"presence_basis":v.reason,"event":v.last_event,
                "appearance_support_decay":support,
                "confirmed_tick":v.last,"motion":v.motion,"seconds_unseen":(t-v.last)/2}
            if v.state=="CONFIRMED_PRESENT":
                base["observed"].append(payload)
            elif v.state=="ESTIMATED_PRESENT":
                base["estimated"].append(payload)
            elif v.state in ("UNKNOWN","OCCLUDED"):
                base["unknown"].append(payload)
            else:
                base["exit_candidates"].append(payload)
        return base

    def snapshot(self,t):
        return {"last_tick":t,"journal_prior_only":True,
                "known":[{"id":v.id,"last_tick":v.last,"state":"UNKNOWN"} for v in self.tracks.values() if t-v.last<=150]}


def occupied_states(proposals,tracks,previous,mask,t):
    supported=[q for q in proposals if q["first"]<=t and q["distinct_evidence_events"]>=RULE["occupancy"]["required_position_support_events"]]
    candidates=[]
    for box in tracks["observed"]:
        if box["motion"]!="PARKED":
            continue
        for q in supported:
            distance=float(np.linalg.norm(np.subtract(box["contact"],q["center"])))/max(18,q["box_width"])
            if distance<RULE["occupancy"]["max_normalized_detection_offset"]:
                candidates.append((distance,q["space_id"],box["id"]))
    assignments={}
    used=set()
    for distance,slot,vehicle in sorted(candidates):
        if slot not in assignments and vehicle not in used:
            assignments[slot]=vehicle
            used.add(vehicle)
    out={}
    for q in supported:
        key=q["space_id"]
        x,y,u,v=rectangle(q["vehicle_bbox_proxy"])
        visible=mask.hits[y:v,x:u]>=8
        clear=(visible&~mask.cover[y:v,x:u]&~mask.glare[y:v,x:u]).mean()>.87 if u>x and v>y else False
        # No verified empty template is available for auto proposals. A visible region alone gives no EMPTY label.
        out[key]={"state":"OCCUPIED_CANDIDATE" if key in assignments else "UNKNOWN",
            "owner":assignments.get(key),"visible_proxy":bool(clear),
            "previous_observation":previous.get(key,{}).get("owner")}
    return out
