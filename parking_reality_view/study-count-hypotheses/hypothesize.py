"""Keep alternative count explanations without merging the frozen local identities."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"study-joint-episode-audit"))
from observe_joint import Source
from adjudicate import directional
from core import crop
from packet_engine import iou,width
from source import read,save,digest


@dataclass
class Alternative:
    anchor: str
    other: str
    opened: int
    initial_evidence: dict
    resolved: bool = False


def separation(anchor,child,events,raw,end):
    """Actual simultaneous non-overlapping boxes on distinct local observation chains."""
    for a in events.get(anchor,[]):
        for b in events.get(child,[]):
            if a["camera"]!=b["camera"] or a["chain"]==b["chain"]:
                continue
            cam=a["camera"]
            pa=dict(raw[cam][a["chain"]])
            pb=dict(raw[cam][b["chain"]])
            # Use only shared times in the published event overlap and the current past.
            lo=max(a["path"][0][0],b["path"][0][0])
            hi=min(end,a["last_detection"],b["last_detection"])
            if sum(float(iou(np.asarray(pa[t][:4]),np.asarray(pb[t][:4])))==0
                   for t in pa.keys()&pb.keys() if lo<=t<=hi)>=2:
                return True
    return False


def brightness_polarity(src,cam,path,times,cfg):
    contrast=[]
    for t in times:
        image=src.view(cam,t)
        section=crop(image,path[t])
        if section is not None and section.size:
            contrast.append(float(np.median(section)-np.median(image)))
    if len(contrast)<cfg["shared_observation_ticks_min"]:
        return 0
    threshold=cfg["contrast_magnitude_gray"]
    support=cfg["contrast_support_fraction"]
    if sum(x>=threshold for x in contrast)/len(contrast)>=support:
        return 1
    if sum(x<=-threshold for x in contrast)/len(contrast)>=support:
        return -1
    return 0


def compatibility(src,a,b,t,cfg):
    if a["camera"]==b["camera"]:
        return None
    if max(a["release"],b["release"])>t:
        raise ValueError("Unreleased association evidence")
    pa,pb=(dict((s,r) for s,r in item["path"] if s<=t) for item in (a,b))
    common=sorted(pa.keys()&pb.keys())
    results={"shared_ticks":len(common),"inward_both":False,
             "own_view_growth":None,"brightness_polarity":[],"supported":False}
    if len(common)<cfg["shared_observation_ticks_min"]:
        return results
    # Each camera supplies its own approach trend. No size, speed or axis is
    # compared directly across views.
    results["inward_both"]=directional(list(pa.items()),1) and directional(list(pb.items()),1)
    cut=len(common)//2
    growth=[float(np.median([width(path[s]) for s in common[-cut:]])/
                  np.median([width(path[s]) for s in common[:cut]])) for path in (pa,pb)]
    results["own_view_growth"]=[round(r,3) for r in growth]
    results["brightness_polarity"]=[brightness_polarity(src,event["camera"],path,common,cfg)
                                   for event,path in ((a,pa),(b,pb))]
    x,y=results["brightness_polarity"]
    results["supported"]=bool(results["inward_both"] and min(growth)>=cfg["within_view_growth_min"] and x!=0 and x==y)
    return results


class Counts:
    def __init__(self,initial):
        self.initial=initial
        self.live={}
        self.initial_losses=set()
        self.alternatives=[]
        self.display=[]

    def range_now(self):
        definitive=self.initial-len(self.initial_losses)+sum(self.live.values())
        # All pairs are disjoint, so no shared contribution is deducted twice.
        pairs=[x for x in self.alternatives if not x.resolved and
               (self.live[x.anchor] or self.live[x.other])]
        discount=sum(self.live[x.anchor] and self.live[x.other] for x in pairs)
        return {"lower":definitive-discount,"upper":definitive,
                "unresolved_active":len(pairs),"closed_unresolved":sum(
                    not x.resolved and not(self.live[x.anchor] or self.live[x.other]) for x in self.alternatives)}

    def remember(self,pid,delta):
        if delta>0:
            if pid in self.live:
                raise ValueError("Frozen D reports a second credit for the same presence")
            self.live[pid]=True
        elif pid in self.live:
            if not self.live[pid]:
                raise ValueError("Frozen D reports a second debit for the same presence")
            self.live[pid]=False
        else:
            if pid in self.initial_losses:
                raise ValueError("Repeated initial presence debit")
            self.initial_losses.add(pid)

    def display_delta(self,prior,t,reason):
        delta=self.range_now()["lower"]-prior
        if delta:
            self.display.append({"t":t,"delta":delta,"reason":reason})


def run(root,local,out):
    file=local/"observations-local.json"
    if digest(file)!=read(local/"seal.json")["sha256"]:
        raise ValueError("Frozen observation replay must pass its seal")
    data=read(file)
    src=Source(root)
    if src.fingerprint!=data["input"]:
        raise ValueError("Different cache from frozen D")
    cfg=read(HERE/"protocol.json")
    counter=Counts(cfg["initial_count"])
    checks=[]
    packets=[]
    credited={}
    for tick,packet in data["snapshots"].items():
        t=int(tick)
        if t>cfg["end_s"]:
            break
        events={}
        for e in packet["events"].values():
            events.setdefault(e["presence"],[]).append(e)
        for alt in counter.alternatives:
            if not alt.resolved and separation(alt.anchor,alt.other,events,data["local_chains"],t):
                prior=counter.range_now()["lower"]
                alt.resolved=True
                counter.display_delta(prior,t,"SEPARATE_OBSERVATION_NOW_SUPPORTED")
                checks.append({"t":t,"presence":alt.other,"decision":"SEPARATE_OBSERVATION_NOW_SUPPORTED"})
        for row in packet["D_decisions"]:
            pid=row["presence"]
            prior=counter.range_now()["lower"]
            reason="FROZEN_D_PRESENTATION"
            if row["delta"]==1:
                candidate=packet["events"][row["candidate"]]
                reserved={p for a in counter.alternatives for p in (a.anchor,a.other)}
                assessed=[]
                for anchor,is_live in counter.live.items():
                    if not is_live or anchor==pid:
                        continue
                    # Score only released motion, not a box seen in the future
                    # or an uncredited nearby detection.
                    other=packet["events"][credited[anchor]]
                    cue=compatibility(src,other,candidate,t,cfg)
                    if cue is not None:
                        cue["anchor"]=anchor
                        cue["same_view_separation_veto"]=separation(anchor,pid,events,data["local_chains"],t)
                        assessed.append(cue)
                supported=[q for q in assessed if q["supported"] and not q["same_view_separation_veto"]]
                if len(supported)==1 and supported[0]["anchor"] not in reserved:
                    alternative=supported[0]
                    counter.alternatives.append(Alternative(alternative["anchor"],pid,t,alternative))
                    reason="DEFER_DISTINCT_CREDIT_WITHOUT_MERGING_ID"
                elif supported:
                    reason="COMPETING_OR_RESERVED_ANCHORS_SHOW_SEPARATE"
                elif any(q["same_view_separation_veto"] for q in assessed):
                    reason="SEPARATION_VETO_SHOW_SEPARATE"
                else:
                    reason="NO_POSITIVE_CROSS_VIEW_SUPPORT"
                checks.append({"t":t,"presence":pid,"decision":reason,"assessed":assessed})
                credited[pid]=row["candidate"]
            counter.remember(pid,row["delta"])
            counter.display_delta(prior,t,reason)
        interval=counter.range_now()
        packets.append({"t":t,"displayed":interval["lower"],**interval})
    out.mkdir(parents=True,exist_ok=True)
    dest=out/"hypotheses-local.json"
    save(dest,{"source":digest(file),"case_period_s":cfg["end_s"],"config_sha256":digest(HERE/"protocol.json"),
               "checks":checks,"packets":packets,"displayed_deltas":counter.display,
               "hypotheses":[{**vars(a),"branches":["EXISTING_MOVEMENT_OTHER_VIEW","DISTINCT_NEW_VEHICLE"]}
                             for a in counter.alternatives],"confirmed_identity_links":[]})
    save(out/"seal.json",{"sha256":digest(dest)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","local","out"):
        cli.add_argument(key,type=Path)
    run(**vars(cli.parse_args()))
