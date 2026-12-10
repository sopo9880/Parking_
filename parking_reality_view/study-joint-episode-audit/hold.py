"""Isolate a detector-class split at a single image edge without merging IDs."""
import argparse
from pathlib import Path

import numpy as np

from observe_joint import HERE
from packet_engine import center,iou,WIDTH,HEIGHT
from source import read,save,digest


def shared_outward_axis(rows,edge,margin):
    first,last=rows[0][1],rows[-1][1]
    x,y=center(last)-center(first)
    return (edge[0]<=margin and x<0, edge[1]<=margin and y<0,
            edge[2]>=WIDTH-margin and x>0, edge[3]>=HEIGHT-margin and y>0)


def boundary_alias(previous,current,cfg):
    if previous["camera"]!=current["camera"] or previous["chain"]==current["chain"]:
        return None
    past,new=previous["path"],current["path"]
    if len(past)<2 or len(new)<2 or past[-1][0]!=new[0][0]:
        return None
    t,a=past[-1]
    _,b=new[0]
    j=float(iou(np.array(a[:4]),np.array(b[:4])))
    if a[5]==b[5] or j<cfg["coincident_box_iou_min"]:
        return None
    margin=cfg["shared_edge_margin_px"]
    if not any(x and y for x,y in zip(shared_outward_axis(past,a,margin),
                                       shared_outward_axis(new,b,margin),strict=True)):
        return None
    return {"shared_capture_s":t,"coincident_box_iou":round(j,4),
            "old_detector_class":int(a[5]),"new_detector_class":int(b[5])}


def separates(old,new,chains,t,start):
    a={s:r for s,r in chains[old["camera"]][old["chain"]] if start<s<=t}
    b={s:r for s,r in chains[new["camera"]][new["chain"]] if start<s<=t}
    return sum(float(iou(np.array(a[s][:4]),np.array(b[s][:4])))==0 for s in a.keys()&b)>=2


def run(local,out):
    path=local/"observations-local.json"
    if digest(path)!=read(local/"seal.json")["sha256"]:
        raise ValueError("Input observations must be sealed before comparison")
    data=read(path)
    cfg=read(HERE/"hold-protocol.json")
    pending={}
    dismissed=set()
    ledger=[]
    issued=[]
    trace=[]
    for key,packet in data["snapshots"].items():
        t=int(key)
        if t>cfg["end_s"]:
            break
        events=packet["events"]
        availability=data["local_chains"]
        for presence,p in list(pending.items()):
            new=events[p["row"]["candidate"]]
            prev=events[p["against"]]
            if separates(prev,new,availability,t,p["evidence"]["shared_capture_s"]):
                ledger.append({**p["row"],"t":t,"study_status":"RELEASED_AFTER_LOCAL_SEPARATION"})
                trace.append({"time":t,"presence":presence,"state":"RELEASED_AFTER_LOCAL_SEPARATION"})
                del pending[presence]
        for row in packet["D_decisions"]:
            presence=row["presence"]
            if row["delta"]<0 and presence in pending:
                trace.append({"time":t,"presence":presence,"state":"UNRESOLVED_AT_LOSS_NO_DEBIT"})
                del pending[presence]
                dismissed.add(presence)
                continue
            if row["delta"]<0 and presence in dismissed:
                continue
            if row["delta"]==1:
                event=events[row["candidate"]]
                matches=[]
                # Earlier accepted proposals remain contextual evidence even if D has
                # already posted a loss. Neither track owns a confirmed vehicle ID.
                for old in issued:
                    if old["presence"]==presence:
                        continue
                    old_key=old["candidate"]
                    comparison=boundary_alias(events[old_key],event,cfg)
                    if comparison:
                        matches.append((old_key,comparison))
                if len(matches)==1:
                    anchor,evidence=matches[0]
                    pending[presence]={"row":row,"against":anchor,"evidence":evidence}
                    trace.append({"time":t,"presence":presence,"state":"HELD_EDGE_CLASS_SPLIT_HYPOTHESIS",
                                  "anchor":anchor,**evidence})
                    continue
                issued.append(row)
            ledger.append(row.copy())
    out.mkdir(parents=True,exist_ok=True)
    target=out/"comparison-local.json"
    save(target,{"input_seal":digest(path),"config_sha256":digest(HERE/"hold-protocol.json"),
                 "new_ledger":ledger,"trace":trace,"pending":list(pending)})
    save(out/"seal.json",{"sha256":digest(target)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("local","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
