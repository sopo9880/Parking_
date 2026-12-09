"""Separate motion discovery, origin evidence, and signed count decisions."""
from collections import Counter
from math import floor

import numpy as np

from source import CLOCK,CAMS,witness,rec,normalized,center,width,same_camera_path,descriptor_distance


def ledger_row(candidate,end,reason,delta=None,parent=None):
    return {"candidate":candidate["id"],"t":end,"seen":candidate["seen"],
            "delta":candidate["sign"] if delta is None else delta,"reason":reason,"parent":parent}


def reversal(ledger,target,candidate,end,reason,evidence_s=None,witness_id=None):
    if any(r["parent"]==target["candidate"] for r in ledger) or target["t"]>=end:
        return False
    event=ledger_row(candidate,end,reason,-target["delta"],target["candidate"])
    if evidence_s is not None:
        if evidence_s>end:
            raise ValueError("Future evidence cannot revise a past decision")
        event["seen"]=evidence_s
    if witness_id is not None:
        event["witness_path_id"]=witness_id
    ledger.append(event)
    return True


def pause_inside(path):
    if len(path)<5:
        return False
    edges=[(b-a,normalized(row,next_row)) for (a,row),(b,next_row) in zip(path,path[1:])]
    moving=False
    rested=0.
    for gap,amount in edges:
        if gap<=1.1 and amount>=.11:
            if moving and rested>=1.5:
                return True
            moving=True
            rested=0.
        elif gap<=1.1 and amount<=.06:
            rested+=gap
        else:
            rested=0.
    return False


def prior_parked_paths(src,cam,prefix,at):
    begin,row=prefix[0]
    answer=[]
    for p in src.parking:
        if p["camera"]!=cam or p["at"]>at or not 0<begin-p["last"]<=40:
            continue
        evidence=src.prefix(p["path_id"],at)
        x=evidence[-1]
        if normalized(x[1],row)<.18 and descriptor_distance(src,cam,x,prefix[0])>=.74:
            answer.append(p["path_id"])
    return answer


def directional(path,sign):
    middle=path[:6] if sign>0 else path[-6:]
    return witness([rec(t,b) for t,b in middle],sign>0)


def motion_score(path):
    if len(path)<2:
        return 0.,0
    times=np.asarray([x[0] for x in path])
    centers=np.array([center(x[1]) for x in path])
    scale=max(16.,float(np.median([width(x[1]) for x in path])))
    steps=np.linalg.norm(np.diff(centers,axis=0),axis=1)/scale
    valid=(np.diff(times)<=1.05)&(steps>=.048)
    span=float(np.linalg.norm(np.ptp(centers,axis=0)))/scale
    return span,int(valid.sum())


def can_return(cam,prior,current,seen):
    if not prior or not current or current[-1][0]<=seen+.5:
        return False
    # A continuous track rebuilt with at least two shared raw detector witnesses
    # and at least two later detections. Appearance or timing alone cannot retract.
    after=sum(t>seen for t,_ in current)
    return after>=2 and same_camera_path(prior,current)>=2


class Decisions:
    def __init__(self,source,sig,config,state=None):
        self.src=source
        self.signal=sig
        self.cfg=config
        self.state=state or {"cursor":-1,"pending":{},"adjudications":{}, "E":[],"F":[],
                              "C":[],"D":[],"packet_log":[],"ambiguous":{},"parked_registry":{}}

    def cross_evidence(self,entry,end,released):
        a=entry
        path=self.src.prefix(a["path_id"],end)
        if len(path)<3:
            return []
        alternatives=[]
        for b in released:
            if a["camera"]==b["camera"] or abs(a["seen"]-b["seen"])>6:
                continue
            other=self.src.prefix(b["path_id"],end)
            if len(other)<3:
                continue
            one,two=path[-1],other[-1]
            from source import descriptor
            va=descriptor(self.src.view(a["camera"],one[0]),one[1])
            vb=descriptor(self.src.view(b["camera"],two[0]),two[1])
            if float(va@vb)>=.74 and directional(path,a["sign"]) and directional(other,b["sign"]):
                alternatives.append(b["id"])
        return alternatives

    def evaluate(self,r,end,visible):
        limit=r["seen"]+5 if r["sign"]>0 else r["seen"]
        path=self.src.prefix(r["path_id"],min(limit,end))
        if not path:
            return {"state":"PENDING","reason":"NO_OBSERVED_TUBE","origin":"ORIGIN_UNKNOWN"}
        a,b=path[0]
        span,steps=motion_score(path)
        independent=directional(path,r["sign"])
        quiet=self.src.parked_before(r["camera"],a,b)
        initial=self.src.initial_chain(r["camera"],quiet,b)
        parked=prior_parked_paths(self.src,r["camera"],path,end)
        paused=pause_inside(path)
        origin=("INITIAL_PRESENT" if initial else "PARKED_BY_EARLIER_EPISODE" if len(parked)==1 else
                "TEMPORARY_PAUSE" if paused else "NEW_APPEARANCE" if directional(path,1) and len(quiet)<3 else
                "ORIGIN_UNKNOWN")
        trusted_scene=sum(self.signal[z][r["camera"]]["active_frames"]
                          for z in CLOCK if max(0,r["t"]-5)<=z<=min(end,r["t"]+5))
        result={"origin":origin,"visible_path_points":len(path),"stationary_witnesses":len(quiet),
                "parking_candidates":parked,"displacement_widths":round(span,3),
                "moving_step_witnesses":steps,"independent_direction":independent,
                "foreground_frame_witnesses":trusted_scene,"cross_camera_hypotheses":[]}
        if steps<2 or span<.25:
            return {**result,"state":"PENDING","reason":"INSUFFICIENT_DISTINCT_MOTION"}
        if not trusted_scene:
            return {**result,"state":"PENDING","reason":"NO_ACCUMULATED_FOREGROUND"}
        if r["sign"]>0 and origin in ("INITIAL_PRESENT","PARKED_BY_EARLIER_EPISODE","TEMPORARY_PAUSE"):
            return {**result,"state":"REJECT","reason":"NOT_A_NEW_INBOUND_EPISODE"}
        if r["sign"]>0 and origin!="NEW_APPEARANCE":
            return {**result,"state":"PENDING","reason":"ORIGIN_UNRESOLVED"}
        if not independent:
            return {**result,"state":"PENDING","reason":"DIRECTION_NOT_CONFIRMED"}
        cross=self.cross_evidence(r,end,visible)
        result["cross_camera_hypotheses"]=cross
        if cross:
            return {**result,"state":"PENDING","reason":"UNVERIFIED_CROSS_VIEW_CONTINUATION"}
        if r["sign"]<0 and end-r["seen"]<2:
            return {**result,"state":"PENDING","reason":"WAIT_FOR_LOCAL_CONTINUATION"}
        return {**result,"state":"ACCEPT","reason":"PROVISIONAL_VISUAL_DIRECTION"}

    def nearby_same(self,r,end,ledger):
        for old in ledger:
            parent=self.src.candidates[old["candidate"]]
            if parent["camera"]!=r["camera"] or old["delta"]!=r["sign"]:
                continue
            if same_camera_path(self.src.prefix(parent["path_id"],end),
                                self.src.prefix(r["path_id"],end))>=self.cfg["same_camera_witnesses_min"]:
                return True
        return False

    def apply_corrections(self,end):
        ledger=self.state["F"]
        actions=Counter()
        for i,value in enumerate(ledger[:]):
            if value["parent"] is not None:
                continue
            entry=self.src.candidates[value["candidate"]]
            first=self.src.prefix(entry["path_id"],end)
            if value["delta"]>0:
                # A duplicate increase is only undone when the earlier increase
                # and the later one acquire overlapping same-view detector evidence.
                for prior in ledger[:i]:
                    if prior["delta"]!=1 or prior["parent"] is not None:
                        continue
                    base=self.src.candidates[prior["candidate"]]
                    if base["camera"]!=entry["camera"]:
                        continue
                    old=self.src.prefix(base["path_id"],end)
                    was=self.src.prefix(base["path_id"],value["t"])
                    then=self.src.prefix(entry["path_id"],value["t"])
                    if same_camera_path(old,first)>=2 and same_camera_path(was,then)<2:
                        if reversal(ledger,value,entry,end,"DUPLICATE_INCREASE_CONFIRMED"):
                            actions["duplicate"]+=1
                        break
            else:
                if end-value["t"]>self.cfg["local_return_s"]+5:
                    continue
                others=[]
                for fps in (5,):
                    for i,p in enumerate(self.src.graphs[fps]):
                        if p["camera"]!=entry["camera"] or p["available_s"]>end or p["available_s"]<=value["t"]:
                            continue
                        path=self.src.prefix(f"{fps}:{i}",end)
                        if can_return(entry["camera"],first,path,entry["seen"]):
                            others.append((f"{fps}:{i}",path[-1][0]))
                if len(others)==1:
                    witness_id,seen=others[0]
                    if reversal(ledger,value,entry,end,"DECREASE_REVERSED_BY_LOCAL_RETURN",seen,witness_id):
                        actions["return"]+=1
        return dict(actions)

    def step(self,end):
        if end!=0 and end-self.state["cursor"]!=5:
            raise ValueError("Decision packet out of order")
        found=[r for r in self.src.candidates.values() if r["t"]==end]
        for name,fps in (("C",2),("D",5)):
            for r in found:
                if r["source"]==f"GRAPH_{fps}":
                    self.state[name].append(ledger_row(r,end,"DENSE_GRAPH_DIRECTION"))
        discover=[r for r in found if r["source"] in ("ARCHIVED_C","GRAPH_5")]
        for p in self.src.parking:
            if p["at"]==end:
                self.state["parked_registry"][p["path_id"]]=p
        for r in discover:
            self.state["pending"][r["id"]]=r
        visible=[r for r in self.src.candidates.values() if 0<=end-r["t"]<=12 and
                 r["source"] in ("ARCHIVED_C","GRAPH_5")]
        decisions=[]
        for key,r in sorted(self.state["pending"].items(),key=lambda x:(x[1]["t"],x[0])):
            assessment=self.evaluate(r,end,visible)
            state=assessment["state"]
            if state=="ACCEPT" and self.nearby_same(r,end,self.state["E"]):
                assessment.update(state="REJECT",reason="ALREADY_COUNTED_SAME_VIEW_TUBE")
            if state=="PENDING" and end-r["t"]>=self.cfg["ambiguity_wait_s"]:
                assessment["state"]="UNRESOLVED"
            item=self.state["adjudications"].setdefault(key,[])
            item.append({"t":end,**assessment})
            if assessment["state"]=="ACCEPT":
                proposed=ledger_row(r,end,assessment["reason"])
                self.state["E"].append(proposed)
                self.state["F"].append(proposed.copy())
            if assessment["state"]!="PENDING":
                decisions.append(key)
        for key in decisions:
            del self.state["pending"][key]
        changes=self.apply_corrections(end)
        for cam in CAMS:
            stats=self.signal[end][cam]
            visible_here=any(r["camera"]==cam for r in visible)
            if stats["active_frames"]>=2 and not visible_here:
                self.state["ambiguous"].setdefault(cam,[]).append({"t":end,"active_frames":stats["active_frames"],
                                                                  "status":"UNRESOLVED_MOTION_NO_SIGNED_CANDIDATE"})
        self.state["packet_log"].append({"t":end,"motion_candidates":[r["id"] for r in discover],
                                        "resolved":decisions,"corrections":changes,
                                        "count":{arm:18+sum(r["delta"] for r in self.state[arm]) for arm in "CDEF"}})
        self.state["cursor"]=end
