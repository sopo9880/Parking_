"""Causal map-update rehearsal. New candidates never alter the evaluated frozen map."""
import argparse
from pathlib import Path

from frames82 import VIEWS,save
from observe83 import RULE,load,stream
from space83 import tracks,visits,route,slot_clusters,dist,scale


def reconcile(initial,already,candidates,prior,cutoff):
    actions=[]
    for item in candidates:
        pos=item["center"]
        width=scale(item["vehicle_bbox_proxy"])
        if any(dist(pos,n["center"])<=.55*width for n in initial+already):
            continue
        previous=[x for x in prior if x["cutoff"]<cutoff and dist(pos,x["center"])<=.48*width]
        IDs={source["id"] for source in item["source_visits"]}
        traced={x for r in previous for x in r["track_IDs"]}
        stable=bool(previous and IDs-traced and len(IDs|traced)>=2 and item["dwell_seconds"]>=35)
        actions.append({"center":pos,"cutoff":cutoff,"track_IDs":sorted(IDs),"dwell_seconds":item["dwell_seconds"],
                        "status":"SHADOW_PROPOSAL" if stable else "PENDING_EVIDENCE"})
    return actions


def main(a):
    stats={}
    init=RULE["timeline"]["initial_only"][1]
    for tile in VIEWS:
        seen=list(stream(a.root/"observations"/f"{tile}.jsonl"))
        init_graph=load(a.root/"maps"/tile/"initial"/"graph.json")
        pending=[]
        approved=[]
        for lo,hi in zip((600,900,1200,1500,1800,2100,2400),(900,1200,1500,1800,2100,2400,2461)):
            if lo<init:
                raise RuntimeError("Before map commitment")
            t=tracks([r for r in seen if lo<=r["frame"]<hi])
            if any(row[0]>=hi for q in t.values() for row in q):
                raise RuntimeError("Causal review failed")
            traffic,*_=route(t)
            candidate=slot_clusters(visits(t),traffic,"DBSCAN")
            proposed=reconcile(init_graph["slots"],approved,candidate,pending,hi)
            pending.extend(proposed)
            approved.extend(x for x in proposed if x["status"]=="SHADOW_PROPOSAL")
        stats[tile]={"frozen_map_candidates":len(init_graph["slots"]),"pending_observations":len(pending),
             "shadow_proposals":len(approved),"applied_to_online_map":0,"events":pending}
    save(a.root/"incremental-shadow.json",{"chunk_ticks":300,"requires_new_distinct_track_in_later_chunk":True,
         "commit":"prototype review only; original initial map retained","views":stats})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args())
