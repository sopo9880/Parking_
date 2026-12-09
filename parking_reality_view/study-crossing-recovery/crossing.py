"""Detection-first association with a short, camera-local collision hold."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE/"study-hybrid-recovery"))
from hybrid import Engine, Episode, descriptor, match, center, iou
from pixel import bounds


def width(row):
    return max(14.,row[2]-row[0])


def patch(image,box):
    l,t,r,b=bounds(box,image,.16)
    if min(r-l,b-t)<7:
        return None
    crop=cv.resize(image[t:b,l:r],(28,18),interpolation=cv.INTER_AREA).astype(np.float32)
    crop-=crop.mean()
    if crop.std()<4:
        return None
    return crop.ravel()/np.linalg.norm(crop)


@dataclass
class Evidence:
    stamp: float
    row: np.ndarray
    velocity: np.ndarray
    patches: tuple

    def at(self,t):
        return center(self.row[:4])+self.velocity*(t-self.stamp)


@dataclass
class Hold:
    started: float
    group: int
    own: Evidence
    other: Evidence


class Selective(Engine):
    """E only expands misses. F abstains and retains separate hypotheses at crossings."""
    def __init__(self,mode,fps,base,flow,config):
        super().__init__("C_hybrid",fps,base,flow)
        self.mode_key=mode
        self.settings=config
        self.holds={}
        self.counter=Counter()
        self.clean=defaultdict(list)
        self.last_raw=None
        self.group_serial=0

    def evidence(self,key):
        recent=self.clean[key][-3:]
        if len(recent)<2:
            return None
        t,row,_=recent[-1]
        seed,old,_=recent[0]
        dt=t-seed
        if not .05<dt<=2.0:
            return None
        velocity=(center(row[:4])-center(old[:4]))/dt
        patches=tuple(v for _,_,v in recent if v is not None)
        return Evidence(t,row,velocity,patches)

    def remember(self,key,t,row,image):
        recent=self.clean[key]
        recent.append((t,row.copy(),patch(image,row[:4])))
        del recent[:-3]

    def detect_groups(self,t,dets,normal,active):
        if self.last_raw is None or len(dets)<2:
            return
        prev_t,prior,previous_image=self.last_raw
        if not .08<=t-prev_t<=.75:
            return
        backwards={j:i for i,j in match(prior,dets,.80).items()}
        reverse={j:k for k,j in normal.items()}
        pending={}
        for key,j in normal.items():
            if key in self.holds:
                continue
            own=self.evidence(key)
            if own is None:
                continue
            for k,other in enumerate(dets):
                if k==j or k not in backwards or iou(dets[j,:4],other[:4])>.84:
                    continue
                rival=reverse.get(k)
                old=prior[backwards[k]]
                rival_v=(center(other[:4])-center(old[:4]))/(t-prev_t)
                pos=center(other[:4])-center(dets[j,:4])
                velocity=rival_v-own.velocity
                scale=max(width(dets[j]),width(other))
                closing=float(velocity@pos)<0
                energy=float(velocity@velocity)
                if not closing or energy<(self.settings["relative_min_speed_width_s"]*scale)**2:
                    continue
                tau=min(self.settings["crossing_lookahead_s"],-float(velocity@pos)/energy)
                if (np.linalg.norm(pos)>self.settings["crossing_neighbor_width"]*scale or
                    np.linalg.norm(pos+tau*velocity)>self.settings["crossing_contact_width"]*scale):
                    continue
                score=float(np.linalg.norm(pos+tau*velocity)/scale)
                rival_signature=patch(previous_image,old[:4])
                rival_known=self.evidence(rival) if rival is not None else None
                rival_patches=(rival_known.patches if rival_known is not None else
                               (rival_signature,) if rival_signature is not None else ())
                candidate=(score,own,Evidence(t,other.copy(),rival_v,rival_patches),rival)
                if key not in pending or score<pending[key][0]:
                    pending[key]=candidate
        if not pending:
            return
        # Adjacent tracked participants share the anonymous competitor's safety rule
        # and cannot claim the same detection on exit.
        for key,(_,own,other,rival) in pending.items():
            if key in self.holds:
                continue
            self.group_serial+=1
            group=self.group_serial
            self.holds[key]=Hold(t,group,own,other)
            self.counter["group_created"]+=1
            if rival is None:
                self.counter["anonymous_competitor"]+=1
            elif rival not in self.holds and rival in active:
                witness=self.evidence(rival)
                if witness is not None:
                    self.holds[rival]=Hold(t,group,witness,own)
                    self.counter["tracked_competitor"]+=1

    def exit_options(self,key,t,dets,image,occupied):
        h=self.holds[key]
        own,other=h.own,h.other
        target,rival=own.at(t),other.at(t)
        if t<=h.started or np.linalg.norm(target-rival)<.70*max(width(own.row),width(other.row)):
            return []
        candidates=[]
        for j,row in enumerate(dets):
            if j in occupied or self.known_stationary(self.tracks[key],row[:4]):
                continue
            box=row[:4]
            scale=max(width(own.row),width(row))
            here=center(box)
            error=float(np.linalg.norm(here-target))/scale
            rival_error=float(np.linalg.norm(here-rival))/scale
            if error>self.settings["group_position_error_width"] or rival_error-error<self.settings["group_position_margin_width"]:
                continue
            if not .60<=width(row)/width(own.row)<=1.65:
                continue
            # Distinct detections in close contact are still a crossing, not an exit.
            if any(i!=j and (iou(box,other_row[:4])>.23 or
                   np.linalg.norm(here-center(other_row[:4]))<.62*scale) for i,other_row in enumerate(dets)):
                continue
            current=patch(image,box)
            if current is None or not own.patches:
                continue
            similarity=max(float(current@p) for p in own.patches)
            rival_similarity=max((float(current@p) for p in other.patches),default=-1.)
            if similarity<self.settings["group_descriptor_min"] or (
                    rival_similarity>=.50 and similarity-rival_similarity<.12):
                continue
            candidates.append((.65*error+.35*(1-similarity),j))
        candidates.sort()
        if len(candidates)>1 and candidates[1][0]-candidates[0][0]<self.settings["group_cost_margin"]:
            return []
        return candidates[:1]

    def assignment(self,t,dets,image,active,hints):
        ids=list(active)
        standard=match([active[k].detector[-1][1] for k in ids],dets,min(.75,.33+1/self.fps))
        normal={}
        for i,j in standard.items():
            tr=active[ids[i]]
            if self.known_stationary(tr,dets[j,:4]):
                tr.diagnostics["stationary_veto"]+=1
            else:
                normal[ids[i]]=j
        self.counter["normal_offered"]+=len(normal)
        if self.mode_key=="F_crossing":
            self.detect_groups(t,dets,normal,active)
        accepted={k:j for k,j in normal.items() if k not in self.holds}
        self.counter["normal_retained"]+=len(accepted)
        occupied=set(accepted.values())
        proposed={}
        remaining=[k for k in ids if k not in accepted]
        if remaining:
            available=[j for j in range(len(dets)) if j not in occupied]
            small=dets[available]
            desc=[descriptor(image,row[:4]) for row in small]
            for key in remaining:
                if key in self.holds:
                    options=self.exit_options(key,t,dets,image,occupied)
                    if options:
                        proposed[key]=(options[0][1],"GROUP")
                    continue
                if not len(small):
                    continue
                tr=active[key]
                miss=replace(tr,missed=max(1,tr.missed))
                options=self.detector_candidates(key,miss,t,small,desc,hints.get(key),None)
                if options:
                    proposed[key]=(available[options[0][1]],"FALLBACK")
        claims=Counter(j for j,_ in proposed.values())
        for k,(j,kind) in proposed.items():
            if claims[j]!=1:
                self.counter["competing_reconnections"]+=1
                continue
            accepted[k]=j
            if kind=="GROUP":
                del self.holds[k]
                self.counter["group_resolved"]+=1
                # Pre-crossing evidence has served its purpose; discard stale direction.
                self.clean[k].clear()
                active[k].templates.clear()
            else:
                self.counter["fallback_connected"]+=1
        return accepted

    def update(self,t,image,detector,arrivals,seed_only=False):
        while self.refs and t-self.refs[0][0]>4:
            past,_=self.refs.popleft()
            for tr in self.tracks.values():
                tr.anchored_rows.pop(past,None)
        raw=None if detector is None else np.asarray(detector,dtype=float).reshape(-1,6)
        reserved=tuple(box for _,box in arrivals)
        dets=(None if raw is None or seed_only else
              np.asarray([row for row in raw if all(iou(row[:4],seed)<.99 for seed in reserved)]).reshape(-1,6))
        boxes=() if dets is None else dets[:,:4]
        active,hints={},{}
        for key,tr in self.tracks.items():
            if tr.closing:
                continue
            last=tr.detector[-1][0]
            # A crossing wait is bounded but is not itself a terminal event.
            if key in self.holds:
                if t-self.holds[key].started<=self.settings["history_window_s"]:
                    active[key]=tr
                    continue
                del self.holds[key]
                self.counter["group_unresolved"]+=1
                tr.closing="unresolved_crossing_timeout"
                continue
            if t-last>self.cfg["detector_lifetime_s"]:
                tr.closing="detector_expired"
                continue
            active[key]=tr
            if tr.flow and not tr.flow.reason:
                found=tr.flow.try_flow(t,image,self.flow_cfg,boxes)
                if found is not None:
                    hints[key]=found
        assigned={} if dets is None or not active else self.assignment(t,dets,image,active,hints)
        for key,tr in active.items():
            if key in self.holds:
                tr.log.append((t,None,"UNKNOWN"))
                self.counter["crossing_unknown"]+=1
                continue
            if key in assigned:
                row=dets[assigned[key]]
                tr.put_detection(t,row,image,boxes,"D_recovery")
                self.remember(key,t,row,image)
                continue
            if dets is not None:
                tr.missed+=1
            hint=hints.get(key)
            collision=hint is not None and (any(other!=key and iou(h[0],hint[0])>.67 for other,h in hints.items()) or
                any(iou(dets[j,:4],hint[0])>.55 for j in assigned.values()) or
                any(iou(box,hint[0])>.55 for box in reserved))
            if hint is not None and not collision:
                tr.flow.observe(t,image,hint,None,())
                if tr.flow.last_motion>tr.flow.seed_t and t-tr.flow.last_motion<=.25:
                    tr.log.append((t,hint[0].tolist(),"PIXEL_OBSERVED"))
                    continue
            tr.log.append((t,None,"UNKNOWN"))
        for key,box in arrivals:
            if key in self.tracks or raw is None:
                continue
            source=next((row for row in raw if iou(row[:4],box)>=.99),None)
            if source is None:
                raise ValueError("Shared seed detection was absent")
            tr=Episode(t)
            tr.put_detection(t,source,image,raw[:,:4],"D_recovery")
            self.remember(key,t,source,image)
            self.tracks[key]=tr
        if dets is not None:
            self.refs.append((t,raw[:,:4]))
            self.last_raw=(t,raw,image)
