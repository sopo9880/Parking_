"""Three-view observation packets, local motion, and a reversible episode ledger."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-temporal-field"))
from core import descriptor, flow, crop, iou
from run_field import CAMS, read, save, digest

WIDTH,HEIGHT=864.,486.


def packet_clock():
    for end in range(0,1231,5):
        yield end,[max(0,end-4),end-2,end] if end else [0]


def center(box):
    row=np.asarray(box)
    return (row[:2]+row[2:4])*.5


def width(box):
    return max(16.,box[2]-box[0])


def normalized(a,b):
    return float(np.linalg.norm(center(a)-center(b))/max(width(a),width(b)))


def appearance(a,b):
    return float(np.asarray(a)@np.asarray(b))


def border(box,direction,inbound):
    x,y=direction
    if inbound:
        x,y=-x,-y
    l,t,r,b=box[:4]
    guards=((l<.12*WIDTH and x<0),(r>.88*WIDTH and x>0),
            (t<.14*HEIGHT and y<0),(b>.90*HEIGHT and y>0))
    return any(guards)


def witness(records,inbound):
    if len(records)<2:
        return False
    first,last=records[0],records[-1]
    a,b=first["box"],last["box"]
    delta=center(b)-center(a)
    if np.linalg.norm(delta)<max(8.,.19*max(width(a),width(b))):
        return False
    side=a if inbound else b
    direct=border(side,delta,inbound)
    perspective=(side[3]<.33*HEIGHT and
                 ((b[3]>a[3] and width(b)>1.18*width(a)) if inbound else
                  (b[3]<a[3] and width(a)>1.18*width(b))))
    return direct or perspective


def differ(before,after,box):
    if before is None:
        return 0.
    a,b=crop(before,box,.06),crop(after,box,.06)
    if a is None or b is None or a.size==0:
        return 0.
    common=float(np.median(after))-float(np.median(before))
    return float((np.abs(b.astype(float)-a-common)>16).mean())


def make_state():
    return {"packet":-1,"last_frame":None,"seq":0,"event_seq":0,"tracks":{},"events":{},
            "ledger":[],"snapshots":[],"clock":[],"correction_count":0}


class Recorder:
    def __init__(self,settings,state=None):
        self.cfg=settings
        self.s=state if state is not None else make_state()

    def eligible(self,cam,t):
        return [(key,x) for key,x in self.s["tracks"].items() if x["cam"]==cam and
                0<t-x["obs"][-1]["t"]<=self.cfg["local_link_max_gap_s"]]

    def associate(self,t,cam,boxes,image,old_image):
        items=self.eligible(cam,t)
        features=[descriptor(image,row).tolist() for row in boxes]
        costs=np.full((len(items),len(boxes)),10.)
        for i,(key,track) in enumerate(items):
            history=track["obs"]
            last=history[-1]
            dt=t-last["t"]
            velocity=np.zeros(2)
            if len(history)>1:
                old=history[-2]
                velocity=(center(last["box"])-center(old["box"]))/max(1,last["t"]-old["t"])
            predicted=center(last["box"])+velocity*min(dt,2)*.70
            for j,row in enumerate(boxes):
                scale=max(width(last["box"]),width(row))
                if min(width(last["box"]),width(row))/scale<.49:
                    continue
                residual=np.linalg.norm(predicted-center(row))/scale
                direct=normalized(row,last["box"])
                if direct>.33+.34*dt or residual>.31+.29*dt:
                    continue
                sim=appearance(last["appearance"],features[j])
                penalty=.08*(row[5]!=last["box"][5])
                cost=.43*residual+.21*(1-iou(np.asarray(last["box"][:4]),row[:4]))+.18*(1-max(0,sim))+penalty+.03*dt
                # A persistent stationary neighbor still visible apart from this mover.
                if direct>.16 and np.linalg.norm(velocity)>.08*scale and any(
                        other_id!=key and other["dwell"]>=4 and
                        iou(np.asarray(other["obs"][-1]["box"][:4]),row[:4])>.53
                        for other_id,other in items):
                    continue
                if cost<.59:
                    costs[i,j]=cost
        assigned={}
        blocked=0
        if len(items) and len(boxes):
            for i,j in zip(*linear_sum_assignment(costs)):
                if costs[i,j]>=.59:
                    continue
                rows=np.delete(costs[i],j)
                cols=np.delete(costs[:,j],i)
                runner=min(rows.min(initial=10.),cols.min(initial=10.))
                moved=normalized(items[i][1]["obs"][-1]["box"],boxes[j])>.12
                if moved and runner-costs[i,j]<.06:
                    blocked+=1
                    continue
                assigned[j]=items[i][0]
        frame={"camera":cam,"t":t,"detections":len(boxes),"links":len(assigned),"ambiguous_links":blocked,
               "motion_evidence":0,"pixel_motion":0,"updated_events":[]}
        for j,row in enumerate(boxes):
            key=assigned.get(j)
            observation={"t":t,"box":row.tolist(),"appearance":features[j],
                         "change":differ(old_image,image,row),"pixel_flow":False}
            if key is None:
                self.s["seq"]+=1
                key=str(self.s["seq"])
                self.s["tracks"][key]={"cam":cam,"first":t,"obs":[observation],"event":None,"dwell":0,
                                        "parked_anchor":False}
                continue
            track=self.s["tracks"][key]
            last=track["obs"][-1]
            dt=t-last["t"]
            distance=normalized(row,last["box"])
            if dt<=2 and distance>.13 and old_image is not None and last["t"]==self.s["last_frame"]:
                patch=flow(old_image,image,last["box"])
                if patch is not None:
                    displacement=center(row)-center(last["box"])
                    observation["pixel_flow"]=bool(np.dot(patch,displacement)>0 and
                                                    np.linalg.norm(patch-displacement)<.45*width(row))
            frame["pixel_motion"]+=observation["pixel_flow"]
            if distance<=.075 and iou(np.asarray(last["box"][:4]),row[:4])>.65:
                track["dwell"]+=dt
                track["parked_anchor"]|=track["dwell"]>=4
            else:
                track["dwell"]=0
            track["obs"].append(observation)
            del track["obs"][:-9]
            history=track["obs"]
            recent=[z for z in history if t-z["t"]<=5]
            shift=[normalized(a["box"],b["box"]) for a,b in zip(recent,recent[1:])]
            pixels=any(a["pixel_flow"] for a in recent[1:])
            changed=sum(a["change"]>=.12 for a in recent[1:])
            moving=(sum(d>=.13 for d in shift)>=2 and sum(shift)>=.30 and (changed>=1 or pixels)) or (
                distance>=.29 and changed>=1 and pixels)
            if moving:
                frame["motion_evidence"]+=1
                if track["event"] is None:
                    track["event"]=self.event(t,cam,recent,track["parked_anchor"],track["first"],key)
                event=self.s["events"][track["event"]]
                event["status"]="MOVING"
                event["last_motion"]=t
                event["seen"]=t
                event["frames"].extend(z for z in recent if z["t"]>event["last_saved"])
                event["last_saved"]=event["frames"][-1]["t"]
                event["outward"]|=witness(recent,False)
                event["last_outward"]=t if witness(recent,False) else event["last_outward"]
                frame["updated_events"].append(track["event"])
            elif track["event"] is not None:
                event=self.s["events"][track["event"]]
                event["seen"]=t
                if track["dwell"]>=4 and event["status"]!="PARKED":
                    event["status"]="PARKED"
                    event["parked_at"]=t
                elif event["status"]=="MOVING":
                    event["status"]="PAUSE_OR_OCCLUDED"
        return frame

    def event(self,t,cam,records,parked,first,source_track):
        origin=("PARKED_DEPARTURE" if parked else "EDGE_APPEARANCE"
                if first>0 and witness(records,True) else "ORIGIN_UNKNOWN")
        self.s["event_seq"]+=1
        key=str(self.s["event_seq"])
        self.s["events"][key]={"camera":cam,"views":[cam],"source_track":source_track,
               "first":records[0]["t"],"seen":t,"last_motion":t,"last_saved":-1,
               "origin":origin,"frames":[],"status":"MOVING","outward":False,
               "last_outward":None,"owner":None,"candidates":[],"parked_at":None}
        return key

    def ledger(self,key,amount,clock,seen,reason):
        if any(r["incident"]==key and r["delta"]==amount and r["parent"] is None
               for r in self.s["ledger"]):
            return
        self.s["ledger"].append({"id":len(self.s["ledger"])+1,"incident":key,"delta":amount,
            "t":clock,"seen":seen,"reason":reason,"parent":None})

    def retract_loss(self,key,end,child):
        for row in self.s["ledger"][:]:
            if (row["incident"]==key and row["delta"]==-1 and row["parent"] is None and
                not any(x["parent"]==row["id"] for x in self.s["ledger"])):
                self.s["ledger"].append({"id":len(self.s["ledger"])+1,"incident":key,"delta":1,
                         "t":end,"seen":self.s["events"][child]["first"],
                         "reason":"LOCAL_RETURN_OBSERVED","parent":row["id"]})
                self.s["correction_count"]+=1

    def reconcile(self,end):
        bank=self.s["events"]
        grounds=Counter()
        new=[(key,r) for key,r in bank.items() if end-r["first"]<=8 and r["frames"] and not r["owner"]]
        recent=[(key,r) for key,r in bank.items() if end-r["seen"]<=self.cfg["parked_memory_s"]
                and r["frames"] and not r["owner"]]
        proposals={}
        for child,entrant in new:
            start=entrant["frames"][0]
            candidates=[]
            for parent,earlier in recent:
                if parent==child or earlier["first"]>=entrant["first"]:
                    continue
                last=earlier["frames"][-1]
                gap=start["t"]-last["t"]
                sim=appearance(start["appearance"],last["appearance"])
                if last["box"][5]!=start["box"][5]:
                    continue
                if earlier["camera"]==entrant["camera"]:
                    if 0<gap<=self.cfg["local_gap_return_s"] and sim>=.79 and normalized(start["box"],last["box"])<=.40:
                        if earlier["status"]=="PARKED" or entrant["origin"]!="PARKED_DEPARTURE":
                            candidates.append((sim-.25*normalized(start["box"],last["box"]),parent,"LOCAL"))
                elif (-3<=gap<=8 and sim>=.79 and earlier["outward"] and
                      entrant["origin"]=="EDGE_APPEARANCE"):
                    candidates.append((sim,parent,"CROSS_UNVERIFIED"))
            candidates.sort(reverse=True)
            entrant["candidates"]=[{"incident":k,"kind":kind,"score":round(s,4)} for s,k,kind in candidates]
            local=[opt for opt in candidates if opt[2]=="LOCAL"]
            if local and (len(local)==1 or local[0][0]-local[1][0]>=self.cfg["appearance_margin"]):
                proposals[child]=local[0][1]
            grounds["cross_possibilities"]+=sum(x[2]=="CROSS_UNVERIFIED" for x in candidates)
        use=Counter(proposals.values())
        for child,parent in proposals.items():
            if use[parent]!=1 or parent in proposals or bank[parent]["owner"]:
                grounds["competing_return"]+=1
                continue
            bank[child]["owner"]=parent
            bank[parent]["status"]="RETURNED"
            bank[parent]["seen"]=max(bank[parent]["seen"],bank[child]["seen"])
            self.retract_loss(parent,end,child)
            grounds["linked_local_return"]+=1
        for event in bank.values():
            if not event["owner"]:
                continue
            owner=bank[event["owner"]]
            if event["seen"]>=owner["seen"]:
                owner["seen"]=event["seen"]
                owner["last_motion"]=max(owner["last_motion"],event["last_motion"])
                owner["status"]=event["status"]
                latest=event["last_outward"]
                if latest is not None and (owner["last_outward"] is None or latest>owner["last_outward"]):
                    owner["last_outward"]=latest
        for key,event in recent:
            if event["owner"]:
                continue
            positive=any(x["incident"]==key and x["delta"]==1 and x["parent"] is None for x in self.s["ledger"])
            if event["origin"]=="EDGE_APPEARANCE" and not event["candidates"] and end-event["first"]<=8 and not positive:
                self.ledger(key,1,end,event["first"],"NEW_INWARD_MOTION")
                positive=True
            if end-event["seen"]<self.cfg["active_loss_s"] or event["status"]=="PARKED":
                continue
            waiting=event["last_outward"] is not None and event["seen"]-event["last_outward"]<=4
            cross=any(any(c["incident"]==key and c["kind"]=="CROSS_UNVERIFIED" for c in q["candidates"])
                      and end-q["seen"]<=self.cfg["active_loss_s"] for q in bank.values())
            reason="LOST_OUTWARD_HYPOTHESIS" if waiting else "UNRESOLVED_NO_OUTWARD_EVIDENCE"
            if cross:
                reason="OBSERVATION_HANDOFF_UNRESOLVED"
            elif waiting and not (positive or event["origin"]=="PARKED_DEPARTURE"):
                reason="UNRESOLVED_UNKNOWN_ORIGIN"
            if reason=="LOST_OUTWARD_HYPOTHESIS":
                self.ledger(key,-1,end,event["seen"],reason)
            event["status"] = "LOST_ALL_CANDIDATE" if reason=="LOST_OUTWARD_HYPOTHESIS" else "UNKNOWN"
            grounds[reason]+=1
        return grounds

    def packet(self,end,frames):
        if end!=self.s["packet"]+5 and not (end==0 and self.s["packet"]==-1):
            raise ValueError("Packet closes out of order")
        evidence=[]
        for t,observations in frames:
            if t>end or (self.s["last_frame"] is not None and t<=self.s["last_frame"]):
                raise ValueError("Noncausal frame time")
            for cam,(boxes,image,prior) in zip(CAMS,observations,strict=True):
                evidence.append(self.associate(t,cam,boxes,image,prior))
            self.s["last_frame"]=t
            self.s["tracks"]={k:r for k,r in self.s["tracks"].items() if t-r["obs"][-1]["t"]<=5}
        count_before=len(self.s["ledger"])
        grounds=self.reconcile(end)
        flags=dict(Counter(r["origin"] for r in self.s["events"].values() if end-r["seen"]<=5))
        self.s["packet"]=end
        self.s["snapshots"].append({"t":end,"views":evidence,"branches":dict(grounds),"origins":flags,
               "new_ledger_ids":[r["id"] for r in self.s["ledger"][count_before:]],
               "estimated_count":18+sum(r["delta"] for r in self.s["ledger"])})
        self.s["clock"].append(end)
