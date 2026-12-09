"""Anonymous detection fragments and joint recovery from a suspended crossing."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-crossing-recovery"))
from crossing import Selective, Hold, Evidence, Episode, center, descriptor, iou, match, width
from pixel import bounds


def identity_signature(image,box):
    """Use local texture after suppressing the shared silhouette and lighting."""
    l,t,r,b=bounds(box,image,.16)
    if min(r-l,b-t)<7:
        return None
    crop=cv.resize(image[t:b,l:r],(28,18),interpolation=cv.INTER_AREA).astype(np.float32)
    residual=crop-cv.GaussianBlur(crop,(5,5),1.1)
    residual=residual[2:-2,2:-2].ravel()
    norm=np.linalg.norm(residual)
    return residual/norm if norm>=10. else None

@dataclass
class Observation:
    t: float
    row: np.ndarray
    signature: np.ndarray | None
    clear: bool


@dataclass
class Fragment:
    ident: int
    observations: list[Observation]=field(default_factory=list)

    @property
    def last(self):
        return self.observations[-1]

    def velocity(self):
        if len(self.observations)<2:
            return np.zeros(2)
        one,two=self.observations[-2:]
        return (center(two.row[:4])-center(one.row[:4]))/max(.08,two.t-one.t)

    def clear_since(self,t):
        return [o for o in self.observations if o.t>=t and o.clear and o.signature is not None]

    def append(self,obs):
        self.observations.append(obs)
        del self.observations[:-9]


def similarity(signature,templates):
    return max((float(signature@old) for old in templates),default=-1.) if signature is not None else -1.


class Fragments:
    """Association uses only local detector observations, not pre-crossing vehicle IDs."""
    def __init__(self,settings):
        self.cfg=settings
        self.active={}
        self.serial=0

    def step(self,t,dets,image):
        self.active={k:f for k,f in self.active.items() if t-f.last.t<=self.cfg["anonymous_segment_s"]}
        observed=[]
        for j,row in enumerate(dets):
            clear=all(k==j or iou(row[:4],other[:4])<=.18 for k,other in enumerate(dets))
            observed.append(Observation(t,row.copy(),identity_signature(image,row[:4]) if clear else None,clear))
        fragments=list(self.active.values())
        pairs={}
        if observed and fragments:
            costs=np.full((len(fragments),len(observed)),100.)
            for i,f in enumerate(fragments):
                old=f.last
                gap=t-old.t
                v=f.velocity()
                expected=center(old.row[:4])+v*min(.65,gap)
                for j,new in enumerate(observed):
                    scale=max(width(old.row),width(new.row))
                    sigma=scale*(.26+self.cfg["fragment_motion_sigma_width_s"]*gap)
                    error=np.linalg.norm(center(new.row[:4])-expected)/max(5.,sigma)
                    if error>1.8 or not .60<=width(new.row)/width(old.row)<=1.66:
                        continue
                    templates=[o.signature for o in f.clear_since(t-1.5)]
                    appearance=similarity(new.signature,templates)
                    if appearance<.12 and new.signature is not None and templates and gap>.25:
                        continue
                    costs[i,j]=.60*error+.35*(.5 if appearance<0 else 1-appearance)
            for i,j in zip(*linear_sum_assignment(costs)):
                cost=costs[i,j]
                if cost>=1.15:
                    continue
                other=np.delete(costs[i],j)
                reverse=np.delete(costs[:,j],i)
                if min(other.min(initial=100),reverse.min(initial=100))-cost<.10:
                    continue
                fragments[i].append(observed[j])
                pairs[j]=fragments[i]
        for j,obs in enumerate(observed):
            if j not in pairs:
                self.serial+=1
                f=Fragment(self.serial,[obs])
                self.active[f.ident]=f
                pairs[j]=f
        return pairs


def joint(options,margin):
    """Keep only assignments shared by all near-optimal one-to-one group hypotheses."""
    if not options:
        return {}
    remaining=list(options)
    winners={}
    while remaining:
        key=remaining.pop(0)
        members=[key]
        indices={j for j,_ in options[key]}
        change=True
        while change:
            change=False
            for other in remaining[:]:
                possible={j for j,_ in options[other]}
                if indices & possible:
                    indices.update(possible)
                    members.append(other)
                    remaining.remove(other)
                    change=True
        if len(members)>5:
            continue
        hypotheses=[]
        for choices in product(*[[(None,0.)]+options[member][:3] for member in members]):
            ids=[j for j,_ in choices if j is not None]
            if len(ids)==len(set(ids)):
                links={k:j for k,(j,_) in zip(members,choices) if j is not None}
                hypotheses.append((sum(s for _,s in choices),links))
        if not hypotheses:
            continue
        best=max(p for p,_ in hypotheses)
        stable=[links for score,links in hypotheses if score>=best-margin]
        for member,j in stable[0].items():
            if all(o.get(member)==j for o in stable):
                winners[member]=j
    return winners


class Anonymous(Selective):
    """G tracks fragments, H holds identity through gaps, I filters stationary rivals."""
    def __init__(self,variant,fps,base,flow,crossing_settings,settings):
        super().__init__("F_crossing",fps,base,flow,crossing_settings)
        self.variant=variant
        self.plan=settings
        self.fragments=Fragments(settings)
        self.diag=Counter()
        self.frozen_signatures={}
        self.signature_history=defaultdict(list)
        self.current={}

    def remember(self,key,t,row,image,clear=True):
        super().remember(key,t,row,image)
        signature=identity_signature(image,row[:4]) if clear else None
        if signature is not None:
            history=self.signature_history[key]
            history.append((t,row.copy(),signature))
            del history[:-6]

    def freeze_signatures(self,key,hold,dets):
        history=self.signature_history[key]
        own=tuple(v for _,_,v in history[-3:])
        rival=[]
        overlap,index=max(((iou(row[:4],hold.other.row[:4]),j) for j,row in enumerate(dets)),
                          default=(0,-1))
        # The rival witness must be on the separately observed anonymous path and
        # occupy a distinct position from the target at that observation's clock.
        if overlap>=.60:
            companion=self.current[index]
            for obs in reversed(companion.observations):
                if (hold.started-obs.t>1.25 or not obs.clear or obs.signature is None):
                    continue
                nearby=min(history,key=lambda x:abs(x[0]-obs.t),default=None)
                target=(center(nearby[1][:4]) if nearby is not None and abs(nearby[0]-obs.t)<.04
                        else hold.own.at(obs.t))
                distance=np.linalg.norm(center(obs.row[:4])-target)
                if distance>=.82*max(width(obs.row),width(hold.own.row)):
                    rival.append(obs.signature)
                if len(rival)>=2:
                    break
        self.frozen_signatures[key]=own,tuple(rival)

    def rejected_stationary_group(self,key,hold,dets):
        options=[(iou(hold.other.row[:4],row[:4]),j) for j,row in enumerate(dets)]
        overlap,j=max(options,default=(0,-1))
        if overlap<.60:
            return False
        candidate=self.current[j]
        history=candidate.observations
        low=(len(history)>=2 and np.linalg.norm(candidate.velocity())<.24*width(dets[j]))
        old_static=(np.linalg.norm(hold.other.velocity)<.19*width(dets[j]) and
                    self.known_stationary(self.tracks[key],dets[j,:4]))
        return low or old_static

    def start_groups(self,t,dets,normal,active):
        prior=set(self.holds)
        self.detect_groups(t,dets,normal,active)
        for key in set(self.holds)-prior:
            h=self.holds[key]
            if self.variant=="I_stationary" and self.rejected_stationary_group(key,h,dets):
                del self.holds[key]
                self.diag["stationary_group_avoided"]+=1
            else:
                self.freeze_signatures(key,h,dets)
                self.diag["entered"]+=1

    def suspended_options(self,key,h,t,dets,occupied,signatures):
        own,rival=h.own,h.other
        own_patches,rival_patches=signatures
        if not own_patches or not rival_patches:
            self.diag["missing_texture_pair"]+=1
            return []
        if any(similarity(v,rival_patches)>=self.plan["indistinguishable_prior_similarity"] for v in own_patches):
            self.diag["indistinguishable"]+=1
            return []
        gap=t-own.stamp
        found=[]
        for j,row in enumerate(dets):
            if j in occupied or j not in self.current:
                continue
            box=row[:4]
            if key in self.tracks and self.known_stationary(self.tracks[key],box):
                continue
            fragment=self.current[j]
            current=fragment.last
            if not current.clear or current.signature is None:
                self.diag["overlap_observed"]+=1
                continue
            look=similarity(current.signature,own_patches)
            other_look=similarity(current.signature,rival_patches)
            if look<self.plan["appearance_floor"] or look-other_look<self.plan["appearance_margin"]:
                self.diag["identity_appearance"]+=1
                continue
            scale=max(width(own.row),width(row))
            error=np.linalg.norm(center(box)-own.at(t))/scale
            sigma=.37+self.plan["bridge_motion_sigma_width_s"]*min(gap,2.5)
            if error/sigma>1.65 or not .6<=width(row)/width(own.row)<=1.65:
                self.diag["position_uncertainty"]+=1
                continue
            rival_error=np.linalg.norm(center(box)-rival.at(t))/scale
            confirmed=[o for o in fragment.clear_since(h.started)
                       if similarity(o.signature,own_patches)>=self.plan["appearance_floor"]
                       and similarity(o.signature,own_patches)-similarity(o.signature,rival_patches)
                                                                  >=self.plan["appearance_margin"]]
            enough=(len(confirmed)>=2 and confirmed[-1].t-confirmed[-2].t>=
                                   self.plan["independent_observation_s"]-.001)
            separated=np.linalg.norm(own.at(t)-rival.at(t))>=.70*max(width(own.row),width(rival.row))
            short=gap<=1.35 and separated and enough
            extended=(self.variant!="G_paths" and enough and look>=.66 and
                      look-other_look>=.20 and not any(k!=j and iou(box,r[:4])>.22 for k,r in enumerate(dets)))
            if not (short or extended):
                self.diag["pending_fragment_observation"]+=1
                continue
            score=.62*look+.26*(1-min(1.,error/(1.65*sigma)))+.12*enough
            if separated and rival_error>error:
                score+=.05
            found.append((j,float(score)))
        found.sort(key=lambda x:-x[1])
        return found[:3]

    def assignment(self,t,dets,image,active,hints):
        ids=list(active)
        preferred=match([active[k].detector[-1][1] for k in ids],dets,min(.75,.33+1/self.fps))
        normal={}
        for i,j in preferred.items():
            if not self.known_stationary(active[ids[i]],dets[j,:4]):
                normal[ids[i]]=j
        self.start_groups(t,dets,normal,active)
        accepted={k:j for k,j in normal.items() if k not in self.holds}
        occupied=set(accepted.values())
        trusted={}
        held=[key for key in active if key in self.holds]
        for key in held:
            options=self.exit_options(key,t,dets,image,occupied)
            if options:
                trusted[key]=[(j,1.30-cost/4) for cost,j in options]
        recovered=joint(trusted,self.plan["global_assignment_margin"])
        outstanding=set(held)-recovered.keys()
        claimed=occupied|set(recovered.values())
        # Only fill unresolved identities. An anonymous continuation cannot
        # replace a stable, jointly unambiguous direct crossing match.
        choices={key:self.suspended_options(key,self.holds[key],t,dets,claimed,
                                             self.frozen_signatures.get(key,((),())))
                 for key in outstanding}
        for key in outstanding:
            h=self.holds[key]
            if not h.other.patches:
                continue
            if any(k!=key and np.linalg.norm(other.own.at(t)-h.other.at(t))<.38*width(h.other.row)
                   for k,other in self.holds.items()):
                continue
            reverse=Hold(h.started,h.group,h.other,h.own)
            target,rival=self.frozen_signatures.get(key,((),()))
            choices[("anonymous",h.group)]=self.suspended_options(("anonymous",h.group),reverse,t,dets,claimed,
                                                                  (rival,target))
        recovered.update(joint({key:o for key,o in choices.items() if o},self.plan["global_assignment_margin"]))
        occupied.update(recovered.values())
        for key,j in recovered.items():
            if key not in self.holds:
                continue
            accepted[key]=j
            del self.holds[key]
            self.frozen_signatures.pop(key,None)
            self.signature_history[key].clear()
            active[key].templates.clear()
            self.clean[key].clear()
            self.diag["recovered_by_joint_group"]+=1
        # Keep otherwise ordinary D fallback limited to unallocated observations.
        available=[j for j in range(len(dets)) if j not in occupied]
        fallback={}
        if available:
            small=dets[available]
            features=[descriptor(image,row[:4]) for row in small]
            for key,tr in active.items():
                if key in accepted or key in self.holds:
                    continue
                candidates=self.detector_candidates(key,replace(tr,missed=max(1,tr.missed)),
                                                    t,small,features,hints.get(key),None)
                if candidates:
                    fallback[key]=available[candidates[0][1]]
        votes=Counter(fallback.values())
        accepted.update({key:j for key,j in fallback.items() if votes[j]==1})
        return accepted

    def update(self,t,image,detector,arrivals,seed_only=False):
        while self.refs and t-self.refs[0][0]>4:
            past,_=self.refs.popleft()
            for tr in self.tracks.values():
                tr.anchored_rows.pop(past,None)
        raw=None if detector is None else np.asarray(detector,dtype=float).reshape(-1,6)
        dets=(None if raw is None or seed_only else np.asarray([row for row in raw if not any(
              iou(row[:4],box)>=.99 for _,box in arrivals)]).reshape(-1,6))
        boxes=() if dets is None else dets[:,:4]
        if dets is not None:
            self.current=self.fragments.step(t,dets,image)
        active,hints={},{}
        for key,tr in self.tracks.items():
            if tr.closing:
                continue
            hold=self.holds.get(key)
            last=tr.detector[-1][0]
            if hold is not None:
                limit=self.settings["history_window_s"] if self.variant=="G_paths" else self.plan["identity_hypothesis_s"]
                if t-hold.started<=limit:
                    active[key]=tr
                    continue
                del self.holds[key]
                self.frozen_signatures.pop(key,None)
                self.diag["hypothesis_expired"]+=1
                tr.closing="identity_hypothesis_expired"
                continue
            if t-last>self.cfg["detector_lifetime_s"]:
                tr.closing="detector_expired"
                continue
            active[key]=tr
            if tr.flow and not tr.flow.reason:
                proposal=tr.flow.try_flow(t,image,self.flow_cfg,boxes)
                if proposal is not None:
                    hints[key]=proposal
        assigned={} if dets is None or not active else self.assignment(t,dets,image,active,hints)
        for key,tr in active.items():
            if key in self.holds:
                tr.log.append((t,None,"UNKNOWN"))
                self.diag["suspended_unknown"]+=1
                continue
            if key in assigned:
                row=dets[assigned[key]]
                tr.put_detection(t,row,image,boxes,"D_recovery")
                self.remember(key,t,row,image,self.current[assigned[key]].last.clear)
                continue
            if dets is not None:
                tr.missed+=1
            hint=hints.get(key)
            collision=hint is not None and (any(other!=key and iou(v[0],hint[0])>.67 for other,v in hints.items()) or
                any(iou(dets[j,:4],hint[0])>.55 for j in assigned.values()) or
                any(iou(box,hint[0])>.55 for _,box in arrivals))
            if hint is not None and not collision:
                tr.flow.observe(t,image,hint,None,())
                if tr.flow.last_motion>tr.flow.seed_t and t-tr.flow.last_motion<=.25:
                    tr.log.append((t,hint[0].tolist(),"PIXEL_OBSERVED"))
                    continue
            tr.log.append((t,None,"UNKNOWN"))
        for key,box in arrivals:
            if key in self.tracks or raw is None:
                continue
            found=next((row for row in raw if iou(row[:4],box)>=.99),None)
            if found is None:
                raise ValueError("Shared seed absent from input")
            tr=Episode(t)
            tr.put_detection(t,found,image,raw[:,:4],"D_recovery")
            clear=all(iou(found[:4],other[:4])<=.18 or iou(found[:4],other[:4])>=.99 for other in raw)
            self.remember(key,t,found,image,clear)
            self.tracks[key]=tr
        if dets is not None:
            self.refs.append((t,raw[:,:4]))
            self.last_raw=(t,raw,image)
