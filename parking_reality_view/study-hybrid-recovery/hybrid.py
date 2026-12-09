"""Keep detector identity and a short-lived pixel observation on separate clocks."""
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent.parent
for folder in ("study-pixel-recovery","study-motion-association","study-aisle-count"):
    sys.path.insert(0,str(HERE/folder))
from association import appearance, independently_stationary
from motion import match
from pixel import Track, center, iou, step as pixel_step

MODES=("A_center","B_pixel","C_hybrid","D_recovery")


def descriptor(image,box):
    # Use the frozen short patch with its original coordinate convention.
    gray=cv.resize(image,(216,122),interpolation=cv.INTER_AREA)
    scale=np.array([864/image.shape[1],486/image.shape[0]])
    return appearance(gray,box*np.tile(scale,2))


@dataclass
class Episode:
    born: float
    detector: deque = field(default_factory=lambda:deque(maxlen=3))
    anchored_rows: dict = field(default_factory=dict)
    templates: deque = field(default_factory=lambda:deque(maxlen=3))
    flow: Track | None = None
    missed: int = 0
    log: list = field(default_factory=list)
    diagnostics: Counter = field(default_factory=Counter)
    closing: str | None = None

    def put_detection(self,t,row,image,boxes,mode):
        box=row[:4]
        self.detector.append((t,row.copy()))
        self.anchored_rows[t]=box.copy()
        self.missed=0
        self.log.append((t,box.tolist(),"DETECTION"))
        if mode in ("C_hybrid","D_recovery"):
            self.flow=Track.open(t,image,box,boxes)
        if mode=="D_recovery":
            observed=descriptor(image,box)
            if observed is not None:
                self.templates.append((t,observed))


class Engine:
    """One per camera, arm and FPS. Seeds come from the shared trial, never from Work."""
    def __init__(self,mode,fps,settings,pixel_settings):
        self.mode,self.fps,self.cfg=mode,fps,settings
        self.flow_cfg={**pixel_settings,"max_retry_s":settings["pixel_retry_s"],
                       "max_without_detection_s":settings["pixel_bridge_s"]}
        self.old_flow_cfg=pixel_settings
        self.tracks={}
        self.pure={}
        self.refs=deque()

    def known_stationary(self,track,row):
        return independently_stationary(row,self.refs,track.anchored_rows,track.born)

    def detector_candidates(self,key,track,t,dets,descriptors,proposal,legacy_index):
        if not track.detector:
            return []
        last_t,old_row=track.detector[-1]
        old=old_row[:4]
        dt=t-last_t
        if len(track.detector)>1:
            before_t,before=track.detector[-2]
            velocity=(center(old)-center(before[:4]))/max(.1,last_t-before_t)
            # Reject implausibly long extrapolation when the local motion changes.
            speed=np.linalg.norm(velocity)
            limit=2.5*max(14.,old[2]-old[0])
            velocity*=min(1.,limit/max(1.,speed))
        else:
            velocity=np.zeros(2)
        expect=center(old)+velocity*min(dt,self.cfg["detector_recovery_max_prediction_s"])
        have_flow=proposal is not None
        anchor=center(proposal[0]) if have_flow else expect
        recovering=track.missed>0
        candidates=[]
        for j,row in enumerate(dets):
            box=row[:4]
            width=max(14.,old[2]-old[0],box[2]-box[0])
            size=width/max(14.,min(old[2]-old[0],box[2]-box[0]))
            if size>1.65 or int(old_row[5])!=int(row[5]) or self.known_stationary(track,box):
                if j==legacy_index and self.known_stationary(track,box):
                    track.diagnostics["stationary_veto"]+=1
                continue
            error=float(np.linalg.norm(center(box)-anchor)/width)
            if error>(.30+.13*min(dt,1.8) if recovering else .38) or (
                    not recovering and j!=legacy_index and iou(old,box)<.18):
                continue
            refs=[vector for stamp,vector in track.templates if t-stamp<=self.cfg["appearance_max_age_s"]]
            current=descriptors[j]
            similarity=max((float(v@current) for v in refs),default=None) if current is not None else None
            pixel_witness=have_flow and iou(box,proposal[0])>=.55
            close_competition=any(k!=j and (iou(box,other[:4])>.20 or
                                  np.linalg.norm(center(box)-center(other[:4]))<.52*width)
                                  for k,other in enumerate(dets))
            if recovering:
                if not pixel_witness and (similarity is None or similarity<self.cfg["appearance_min_similarity"]):
                    continue
                if dt>self.cfg["detector_recovery_window_s"]:
                    continue
            elif j!=legacy_index:
                continue
            if close_competition and not pixel_witness and (similarity is None or similarity<.62):
                track.diagnostics["close_ambiguous"]+=1
                continue
            cost=.65*error+.35*(1-(similarity if similarity is not None else .50))
            candidates.append((cost,j))
        candidates.sort()
        if len(candidates)>1 and candidates[1][0]-candidates[0][0]<self.cfg["competition_margin"]:
            track.diagnostics["competing_detections"]+=1
            return []
        return candidates[:1]

    def update(self,t,image,detector,arrivals,seed_only=False):
        while self.refs and t-self.refs[0][0]>4:
            past,_=self.refs.popleft()
            for tr in self.tracks.values():
                tr.anchored_rows.pop(past,None)
        raw=None if detector is None else np.asarray(detector,dtype=float).reshape(-1,6)
        reserved=set()
        if raw is not None and arrivals:
            for _,target in arrivals:
                viable=[(iou(target,row[:4]),index) for index,row in enumerate(raw)]
                overlap,j=max(viable,default=(0,-1))
                if overlap>=.99:
                    reserved.add(j)
        dets=None if raw is None or seed_only else np.asarray([row for j,row in enumerate(raw) if j not in reserved]).reshape(-1,6)
        boxes=() if dets is None else dets[:,:4]
        if self.mode=="B_pixel":
            self.update_pixel_only(t,image,boxes,dets,arrivals,raw)
            return

        active={}
        pixel={}
        for key,tr in self.tracks.items():
            if tr.closing:
                continue
            if t-tr.detector[-1][0]>self.cfg["detector_lifetime_s"]:
                tr.closing="detector_expired"
                continue
            active[key]=tr
            if tr.flow and not tr.flow.reason:
                state=tr.flow.try_flow(t,image,self.flow_cfg,boxes)
                if state is not None:
                    pixel[key]=state
        assigned={}
        if dets is not None and active:
            ids=list(active)
            proposed=match([active[k].detector[-1][1] for k in ids],dets,min(.75,.33+1/self.fps))
            if self.mode=="D_recovery":
                descriptions=[descriptor(image,box) for box in boxes]
                candidates={}
                for i,key in enumerate(ids):
                    options=self.detector_candidates(key,active[key],t,dets,descriptions,pixel.get(key),proposed.get(i))
                    if options:
                        candidates[key]=options[0][1]
                votes=Counter(candidates.values())
                for key,j in candidates.items():
                    if votes[j]==1:
                        assigned[key]=j
                    else:
                        active[key].diagnostics["competing_tracks"]+=1
            else:
                for i,j in proposed.items():
                    k=ids[i]
                    if self.known_stationary(active[k],dets[j,:4]):
                        active[k].diagnostics["stationary_veto"]+=1
                    else:
                        assigned[k]=j

        for key,tr in active.items():
            if key in assigned:
                if tr.missed:
                    tr.diagnostics["detector_resume"]+=1
                tr.put_detection(t,dets[assigned[key]],image,boxes,self.mode)
                continue
            if dets is not None:
                tr.missed+=1
            hint=pixel.get(key)
            blocked=hint is not None and (any(other!=key and iou(other_hint[0],hint[0])>.67
                          for other,other_hint in pixel.items()) or any(
                          owner!=key and iou(dets[j,:4],hint[0])>.55 for owner,j in assigned.items()) or
                          any(iou(box,hint[0])>.55 for _,box in arrivals))
            if hint is not None and not blocked:
                # The local pose must still have observed moving evidence. A stationary
                # optical lock may be background or an occluder.
                tr.flow.observe(t,image,hint,None,())
                if tr.flow.last_motion>tr.flow.seed_t and t-tr.flow.last_motion<=.25:
                    tr.log.append((t,hint[0].tolist(),"PIXEL_OBSERVED"))
                    continue
            elif blocked:
                tr.diagnostics["pixel_conflict"]+=1
            tr.log.append((t,None,"UNKNOWN"))

        for key,box in arrivals:
            if key in self.tracks or raw is None:
                continue
            same=[row for row in raw if iou(row[:4],box)>=.99]
            if not same:
                raise ValueError("Seed is not a shared input detection")
            new=Episode(t)
            new.put_detection(t,same[0],image,raw[:,:4],self.mode)
            self.tracks[key]=new
        if dets is not None:
            self.refs.append((t,raw[:,:4]))

    def update_pixel_only(self,t,image,boxes,dets,arrivals,raw):
        stationary={k:{i for i,box in enumerate(boxes) if self.known_stationary(tr,box)}
                    for k,tr in self.tracks.items() if self.pure[k].reason is None}
        pixel_step(self.pure,t,image,None if dets is None else boxes,stationary,self.old_flow_cfg)
        for key,tr in self.tracks.items():
            flow=self.pure[key]
            if flow.last==t:
                box=flow.box
                tr.log.append((t,box.tolist(),"PIXEL_OBSERVED"))
                if dets is not None:
                    tr.anchored_rows[t]=box.copy()
            elif flow.reason is None:
                tr.log.append((t,None,"UNKNOWN"))
            else:
                tr.closing=flow.reason
        for key,box in arrivals:
            tr=Episode(t)
            self.tracks[key]=tr
            flow=Track.open(t,image,box,raw[:,:4])
            if any(old.reason is None and iou(old.box,box)>.60 for old in self.pure.values()):
                flow.reason="duplicate_seed"
            self.pure[key]=flow
            tr.anchored_rows[t]=box.copy()
            tr.log.append((t,box.tolist(),"DETECTION"))
        if dets is not None:
            self.refs.append((t,raw[:,:4]))
