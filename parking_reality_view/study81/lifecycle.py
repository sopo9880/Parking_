"""Causal per-camera vehicle lifecycle. No physical exit or future input."""
from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2 as cv
import numpy as np

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
W,H=480,270
STEP=.5
ACTIVE=("OBSERVED","MOVING","PARKED","OCCLUDED","LOST","EXIT_CANDIDATE","UNKNOWN")
OBS=("OBSERVED","MOVING","PARKED")


def anchor(row):
    if row.get("contact") is not None:
        return np.asarray(row["contact"],float)
    a,b,c,d=row["box"]
    return np.array([(a+c)*.5,d])


def footprint(row):
    # Motion uses the center of a persistent observation convention; a missing
    # mask lower-edge proxy cannot abruptly change the convention to box-bottom.
    a,b,c,d=row["box"]
    return np.array([(a+c)*.5,(b+d)*.5])


def area(box):
    return max(0,box[2]-box[0])*max(0,box[3]-box[1])


def intersect(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def iou(a,b):
    shared=intersect(a,b)
    return shared/max(area(a)+area(b)-shared,1)


def hist_distance(a,b):
    if a is None or b is None or not len(a) or not len(b) or not np.any(a) or not np.any(b):
        return None
    return float(np.abs(a-b).sum()/2)


def integral_fraction(integral,box,scale=(1,1)):
    if integral is None:return 0.
    x1,y1,x2,y2=np.rint(np.asarray(box)*np.tile(scale,2)).astype(int)
    x1,x2=np.clip([x1,x2],0,integral.shape[1]-1)
    y1,y2=np.clip([y1,y2],0,integral.shape[0]-1)
    if x2<=x1 or y2<=y1:return 0.
    return float((integral[y2,x2]-integral[y1,x2]-integral[y2,x1]+integral[y1,x1])/
                 ((y2-y1)*(x2-x1)))


def masks_cover(vehicle, nearer):
    box=vehicle.box
    if nearer["box"][3]<box[3]-5 or area(nearer["box"])<.30*area(box):
        return 0.
    overlap=intersect(box,nearer["box"])/max(area(box),1)
    poly=nearer.get("polygon")
    if not poly or len(poly)<3 or overlap<.12:
        return overlap
    x1,y1,x2,y2=np.rint(box).astype(int)
    x1,x2=np.clip([x1,x2],0,W);y1,y2=np.clip([y1,y2],0,H)
    if x2<=x1 or y2<=y1:return 0.
    crop=np.zeros((y2-y1,x2-x1),np.uint8)
    cv.fillPoly(crop,[np.rint(np.asarray(poly)-[x1,y1]).astype(np.int32)],1)
    return float(crop.mean())


@dataclass
class Vehicle:
    key:int
    category:int
    source:str
    box:list
    pos:np.ndarray
    contact:np.ndarray
    last:int
    created:int
    confidence:float
    feature:np.ndarray|None
    state:str="OBSERVED"
    motion:str="UNKNOWN"
    speed:np.ndarray=field(default_factory=lambda:np.zeros(2))
    parked_frames:int=0
    node:int|None=None
    lane:int|None=None
    edge_streak:int=0
    edge_name:str|None=None
    neighbors:list=field(default_factory=list)
    missing_since:int|None=None
    reason:str="DETECTOR_OBSERVATION"
    exit_since:int|None=None

    def view(self, tick):
        return {"id":self.key,"source":self.source,"class":self.category,
                "state":self.state,"motion":self.motion,"box":self.box,"contact":self.contact.tolist(),
                "position":self.pos.tolist(),"velocity_px_s":np.round(self.speed,2).tolist(),
                "speed_px_s":round(float(np.linalg.norm(self.speed)),2),"last_observed_frame":self.last,
                "last_observed_seconds":self.last*STEP,"seconds_unseen":(tick-self.last)*STEP,
                "parked_seconds":self.parked_frames*STEP,"confidence":self.confidence,
                "dwell_candidate":self.node,"route_candidate":self.lane,"neighbors":self.neighbors,
                "border":self.edge_name,"reason":self.reason}


class Lifecycle:
    def __init__(self,policy="F",graph=None,structure=None):
        self.policy=policy
        self.graph=graph or {}
        self.structure=cv.integral(structure.astype("uint8")) if structure is not None else None
        self.objects={}
        self.sources={}
        self.next_id=1
        self.events=[]
        self.previous_tick=-1
        self.exits=[]

    def transition(self,v,state,t,reason):
        if v.state!=state:
            self.events.append({"frame":t,"id":v.key,"from":v.state,"to":state,"reason":reason,
                                "last_observed":v.last,"box":v.box,"position":v.pos.tolist(),
                                "end_time":v.exit_since, "edge":v.edge_name})
        v.state=state
        v.reason=reason

    def graph_node(self,row):
        centers=self.graph.get("slots",[])
        q=anchor(row)
        scores=[(np.linalg.norm(q-s["center"]),s) for s in centers]
        if not scores:return None
        d,s=min(scores,key=lambda x:x[0])
        width=s["vehicle_bbox_proxy"][2]-s["vehicle_bbox_proxy"][0]
        return s["id"] if d<=max(7,min(17,.29*width)) else None

    def lane_node(self,row):
        q=anchor(row)
        near=[(np.linalg.norm(q-n["center"]),n["id"]) for n in self.graph.get("lane_nodes",[])]
        if not near:return None
        d,key=min(near)
        return key if d<26 else None

    def edge(self,v):
        box=v.box
        distances=(box[0],W-box[2],box[1],H-box[3])
        outward=(-v.speed[0],v.speed[0],-v.speed[1],v.speed[1])
        m=RULE["motion"]
        choices=[(d,i) for i,(d,s) in enumerate(zip(distances,outward))
                 if d<=m["edge_margin_px"] and s>=m["min_outward_px_s"]]
        return ("LEFT","RIGHT","TOP","BOTTOM")[min(choices)[1]] if choices else None

    def match_alias(self,row,v,t):
        if v is None or v.state=="EXITED" or row["class"]!=v.category:
            return False
        age=(t-v.last)*STEP
        if age>RULE["policy"]["F"]["identity_memory"]:return False
        q=footprint(row)
        prediction=v.pos+v.speed*min(age,2.5)
        distance=min(np.linalg.norm(q-v.pos),np.linalg.norm(q-prediction))
        appearance=hist_distance(v.feature,row.get("appearance"))
        return bool(distance<=max(36,min(90,38+17*age)) and
                    not (appearance is not None and appearance>.63 and iou(v.box,row["box"])<.35))

    def recovery_cost(self,v,row,t):
        if v.state in OBS or v.state=="EXITED" or row["class"]!=v.category:return None
        age=(t-v.last)*STEP
        if age<=0 or age>RULE["policy"]["F"]["identity_memory"]:return None
        appearance=hist_distance(v.feature,row.get("appearance"))
        if appearance is None or appearance>.30:return None
        node=self.graph_node(row)
        if v.motion=="PARKED":
            pred=v.pos
            reach=min(26,max(11,.25*(v.box[2]-v.box[0])))
            if node is not None and v.node is not None and node!=v.node:return None
        else:
            pred=v.pos+v.speed*min(age,2.)
            reach=min(37,15.+age*6.)
            dr=footprint(row)-v.pos
            if age<5 and np.linalg.norm(dr)>8 and (dr@v.speed)<-7*np.linalg.norm(v.speed):return None
        distance=float(np.linalg.norm(footprint(row)-pred))
        scale=abs(np.log(max(area(row["box"]),1)/max(area(v.box),1)))
        if distance>reach or scale>.68:return None
        return .53*appearance/.30+.31*distance/reach+.16*scale/.68

    def assign(self,rows,t):
        pairs={};used=set()
        for i,r in enumerate(rows):
            k=self.sources.get(r["id"])
            v=self.objects.get(k)
            if k not in used and self.match_alias(r,v,t):
                pairs[i]=(k,False)
                used.add(k)
        if self.policy not in ("F","F_RAW"):
            return pairs
        # Require a margin in both directions; do not merge ambiguous look-alikes.
        byrow={}
        byid={}
        for i,r in enumerate(rows):
            if i in pairs:continue
            options=[]
            for k,v in self.objects.items():
                if k in used:continue
                c=self.recovery_cost(v,r,t)
                if c is not None and c<.66:
                    options.append((c,k))
                    byid.setdefault(k,[]).append((c,i))
            if options:byrow[i]=sorted(options)
        for i,options in sorted(byrow.items(),key=lambda it:it[1][0]):
            cost,k=options[0]
            reverse=sorted(byid[k])
            if (k not in used and reverse[0][1]==i
                and (len(reverse)==1 or reverse[1][0]-cost>=.14)
                and (len(options)==1 or options[1][0]-cost>=.14)):
                pairs[i]=(k,True)
                used.add(k)
        return pairs

    def observe(self,v,r,t,recovered):
        target=footprint(r)
        age=(t-v.last)*STEP
        if age>0:
            delta=(target-v.pos)/age
            # Recovered or gapped observations update position without treating a long
            # gap as continuous motion evidence.
            v.speed=v.speed*.5+delta*.5 if age<=STEP else v.speed*.6
            m=RULE["motion"]
            v.parked_frames=v.parked_frames+1 if (age<=STEP and np.linalg.norm(delta)<=m["parked_speed_px_s"]) else 0
            if v.parked_frames>=m["parked_streak"]:v.motion="PARKED"
            elif np.linalg.norm(v.speed)>=m["moving_speed_px_s"]:v.motion="MOVING"
            elif v.motion=="MOVING" and np.linalg.norm(v.speed)<3:v.motion="UNKNOWN"
        v.box=r["box"];v.contact=anchor(r);v.pos=target;v.last=t;v.confidence=r["confidence"]
        new=r.get("appearance")
        if new is not None and r["confidence"]>=.33:
            v.feature=np.asarray(new) if v.feature is None else .75*v.feature+.25*np.asarray(new)
        if r["id"]!=v.source:
            if self.sources.get(v.source)==v.key:self.sources.pop(v.source)
            v.source=r["id"]
        self.sources[r["id"]]=v.key
        v.node=self.graph_node(r);v.lane=self.lane_node(r)
        prev=v.edge_name
        v.edge_name=self.edge(v)
        v.edge_streak=(v.edge_streak+1 if v.edge_name==prev and age==STEP else 1) if v.edge_name else 0
        v.missing_since=None;v.exit_since=None
        state=v.motion if v.motion in ("MOVING","PARKED") else "OBSERVED"
        self.transition(v,state,t,"REIDENTIFIED" if recovered else "DETECTOR_OBSERVATION")
        if recovered:
            self.events.append({"frame":t,"id":v.key,"to":"REIDENTIFIED","source":r["id"],"box":v.box})

    def lost(self,v,rows,t,glare,current_slot):
        age=(t-v.last)*STEP
        max_remove=RULE["policy"]["F"]["identity_memory"]
        if v.missing_since is None:v.missing_since=t
        if self.policy=="A":
            return False
        if isinstance(self.policy,int):
            state="OCCLUDED" if age<=self.policy else "UNKNOWN"
            self.transition(v,state,t,"FIXED_TIMER")
            return age<=self.policy
        if self.policy=="D":
            duration=RULE["policy"]["D"].get(v.motion.lower(),RULE["policy"]["D"]["uncertain"])
            self.transition(v,"OCCLUDED" if age<=duration else "LOST",t,"MOTION_TIMER_ONLY")
            return age<=duration
        oc=RULE["occlusion"]
        cover=max((masks_cover(v,r) for r in rows if r["class"] in (1,2,3,5,7)),default=0)
        structure=integral_fraction(self.structure,v.box)
        reflection=integral_fraction(glare,v.box,(30/W,17/H))
        if v.state=="EXITED":return False
        if (v.motion=="MOVING" and v.edge_name and
                v.edge_streak>=RULE["motion"]["min_edge_streak"] and cover<oc["cover_fraction"]
                and structure<oc["structure_fraction"] and reflection<oc["glare_fraction"]):
            if v.exit_since is None:v.exit_since=t
            confirmed=(t-v.exit_since)*STEP>=RULE["motion"]["exit_confirm_wait_s"]
            self.transition(v,"EXITED" if confirmed else "EXIT_CANDIDATE",t,
                            "OBSERVATION_EDGE_OUTWARD_TRACK+ABSENCE")
            if confirmed:self.exits.append(v.key)
            return False
        v.exit_since=None
        collision=self.policy in ("F","F_RAW") and v.node is not None and current_slot.get(v.node) not in (None,v.key)
        if collision:
            self.transition(v,"UNKNOWN",t,"DWELL_NODE_NOW_HAS_DIFFERENT_OBSERVATION")
            return False
        causes=[k for x,lim,k in ((cover,oc["cover_fraction"],"NEARER_VEHICLE_MASK"),
                                  (structure,oc["structure_fraction"],"STATIC_COLUMN_OR_WALL"),
                                  (reflection,oc["glare_fraction"],"BRIGHT_PANEL_REGION")) if x>=lim]
        params=RULE["policy"]["E" if self.policy=="E" else "F"]
        longkey="stationary_occluded" if v.motion=="PARKED" else "moving_occluded"
        shortkey="no_evidence_parked" if v.motion=="PARKED" else "no_evidence_moving"
        duration=params[longkey] if causes else params[shortkey]
        if causes==["BRIGHT_PANEL_REGION"]:duration=min(duration,3)
        # A dwell node is corroboration, never proof that an undetected car exists.
        if self.policy in ("F","F_RAW") and v.node is not None and v.motion=="PARKED" and causes:
            duration+=params["graph_dwell_support"] if "NEARER_VEHICLE_MASK" in causes else 0
            causes.append("DEVELOPMENT_DWELL")
        if age<=duration:
            self.transition(v,"OCCLUDED" if causes else "LOST",t,
                            "+".join(causes) if causes else "DETECTOR_GAP_SHORT")
            return True
        self.transition(v,"UNKNOWN",t,"EVIDENCE_EXPIRED" if age<=max_remove else "HISTORY_EXPIRED")
        return False

    def step(self,t,rows,glare=None):
        if t<=self.previous_tick:raise ValueError("Causal ingress needs increasing frame indices")
        self.previous_tick=t
        # Copy each dict here so policies cannot create mutable input channels.
        rows=[{**r,"id":str(r["id"])} for r in rows]
        neighbors={i:[j for j,q in enumerate(rows) if j!=i and
                       (intersect(r["box"],q["box"])>0 or np.linalg.norm(footprint(r)-footprint(q))<50)]
                   for i,r in enumerate(rows)}
        pairs=self.assign(rows,t)
        ids={};seen=[];inferred=[];unknown=[];current_slot={}
        for i,r in enumerate(rows):
            if i in pairs:
                k,recovered=pairs[i];v=self.objects[k]
                self.observe(v,r,t,recovered)
            else:
                k=self.next_id;self.next_id+=1
                feature=r.get("appearance")
                v=Vehicle(k,r["class"],r["id"],r["box"],footprint(r),anchor(r),t,t,r["confidence"],
                          None if feature is None else np.asarray(feature))
                self.objects[k]=v
                self.observe(v,r,t,False)
                self.events.append({"frame":t,"id":k,"from":None,"to":"OBSERVED","reason":"NEW_OBSERVATION",
                                    "source":r["id"],"box":r["box"]})
            if v.node is not None:current_slot[v.node]=k
            ids[i]=k
        for i,k in ids.items():
            v=self.objects[k]
            v.neighbors=[ids[j] for j in neighbors[i]]
            seen.append(v.view(t))
        ig=cv.integral(np.asarray(glare,dtype=np.float32).reshape(17,30)/100) if glare is not None else None
        for k,v in list(self.objects.items()):
            if v.last==t:continue
            if v.state=="EXITED":
                if t-v.last>36:
                    if self.sources.get(v.source)==k:self.sources.pop(v.source)
                    del self.objects[k]
                continue
            keep=self.lost(v,rows,t,ig,current_slot)
            if keep:inferred.append(v.view(t))
            elif v.state not in ("EXITED","EXIT_CANDIDATE") and self.policy!="A" and t-v.last<=32:
                unknown.append(v.view(t))
            if t-v.last>36:
                if self.sources.get(v.source)==k:self.sources.pop(v.source)
                del self.objects[k]
        return {"observed":seen,"estimated":inferred,"unknown":unknown,
                "exit_candidates":[v.view(t) for v in self.objects.values() if v.state=="EXIT_CANDIDATE"]}
