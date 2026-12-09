"""Known-truth failure cases and scoped cadence comparisons, independent from history."""
import argparse
from collections import Counter as Totals
from pathlib import Path

import cv2 as cv
import numpy as np

from delta import Counter,Event,Gate
from event86 import Presence
from events import ShortEvidence,center
from field import save

KINDS=("PARKED","POSITION_LEFT","FOV_EXIT","SCOPE_ENTRY","SCOPE_EXIT")
FPS={"new_2":15,"new_5":6,"new_10":3,"new_hybrid":3,"R86_2":15}


def vehicle(key,x,y=138,tone=180):
    x=min(476,max(4,x))
    a,b=max(0,x-19),y-28
    c=min(480,x+19)
    return {"id":key,"box":[a,b,c,y],"polygon":[[int(a/2),int(b/2)],[int(c/2),int(b/2)],
        [int(c/2),int(y/2)],[int(a/2),int(y/2)]],"confidence":.93,"clazz":2,"tone":[tone]*3}


def fixture(name,t):
    base=vehicle("A",160)
    vehicles=[]
    rows=[]
    obscure=False
    if name=="observed_position_departure":
        car=vehicle("A",160+max(0,t-3.2)*45)
        vehicles=[car] if t<8 else []
        rows=vehicles
    elif name=="clean_background_after_unseen_departure":
        vehicles=[base] if 1<=t<5 else []
        rows=vehicles
    elif name=="parked_vehicle_occluded":
        blocker=vehicle("B",162,tone=55)
        vehicles=[base]+([blocker] if 4<=t<6 else [])
        rows=[blocker] if 4<=t<6 else [base]
    elif name=="passing_vehicle_in_front":
        blocker=vehicle("B",100+(t-4)*58,tone=52)
        vehicles=[base]+([blocker] if 4<=t<6 else [])
        rows=[r for r in vehicles if r["id"]!="A" or not 4.72<=t<5.18]
    elif name=="replacement_without_visible_gap":
        vehicles=[base if t<5 else vehicle("B",160,tone=104)]
        rows=vehicles
    elif name=="detector_rekey":
        vehicles=[base]
        rows=[base if t<5 else base|{"id":"new-source-id"}] if not 5<=t<5.5 else []
    elif name=="parking_maneuver":
        vehicles=[vehicle("A",90+46*min(t,2.2))]
        rows=vehicles
    elif name=="brief_stop":
        x=75+42*min(t,2.0)+42*max(0,t-3.)
        vehicles=[vehicle("A",x)]
        rows=vehicles
    elif name in ("moving_fov_exit","verified_scope_entry","duplicate_packet"):
        x=(300 if name=="moving_fov_exit" else 246)+45*t
        vehicles=[vehicle("A",x)] if x<484 else []
        rows=vehicles
    elif name=="verified_scope_exit":
        x=430-43*t
        vehicles=[vehicle("A",x)] if x>-4 else []
        rows=vehicles
    elif name=="interior_handoff":
        vehicles=[vehicle("A",min(475,285+t*37))] if t<5.3 else []
        rows=vehicles
    elif name=="lost_detection_no_visual_change":
        vehicles=[base]
        rows=[base] if t<4 or t>=6.4 else []
    elif name=="obscured_bay_after_departure":
        vehicles=[base] if t<4 else [vehicle("blocker",159,tone=55)]
        rows=vehicles
        obscure=4<=t<9
    elif name=="simultaneous_movement":
        vehicles=[vehicle("A",270+46*t)] if t<4.7 else []
        vehicles+=[vehicle("B",190+39*t,y=204)] if t<7.55 else []
        rows=vehicles
    else:
        raise KeyError(name)
    scene=np.full((135,240),68,np.uint8)
    scene[65:72,30:215]=90
    for obj in vehicles:
        cv.fillPoly(scene,[np.asarray(obj["polygon"],np.int32)],int(obj["tone"][0]))
    return rows,scene,obscure


GATE=Gate("SYNTHETHIC_VERIFIED",(330,245),(330,40))
TRUTH={
 "observed_position_departure":[("POSITION_LEFT",3.85)],
 "clean_background_after_unseen_departure":[("POSITION_LEFT",5.0)],
 "parked_vehicle_occluded":[],
 "passing_vehicle_in_front":[],
 "replacement_without_visible_gap":[("POSITION_LEFT",5.0)],
 "detector_rekey":[],
 "brief_stop":[],
 "parking_maneuver":[("PARKED",4.7)],
 "moving_fov_exit":[("FOV_EXIT",4.05)],
 "verified_scope_entry":[("SCOPE_ENTRY",1.87),("FOV_EXIT",5.28)],
 "verified_scope_exit":[("SCOPE_EXIT",2.33),("FOV_EXIT",10.0)],
 "interior_handoff":[("FOV_EXIT",5.32)],
 "lost_detection_no_visual_change":[],
 "obscured_bay_after_departure":[("POSITION_LEFT",4.0)],
 "simultaneous_movement":[("FOV_EXIT",4.65),("FOV_EXIT",7.52)],
 "duplicate_packet":[("SCOPE_ENTRY",1.87),("FOV_EXIT",5.28)]}


def evaluate_events(s,expected):
    stats={}
    for kind in KINDS:
        model=[x["time"] for x in s if x["state"]==kind and (kind!="PARKED" or x.get("details",{}).get("observed_arrival"))]
        labels=[t for k,t in expected if k==kind]
        found=[]
        chosen=set()
        for t in model:
            candidates=[(abs(y-t),i,y) for i,y in enumerate(labels) if i not in chosen and -.65<=t-y<=2.0]
            if candidates:
                _,j,y=min(candidates)
                chosen.add(j)
                found.append(round(t-y,3))
        stats[kind]={"tp":len(found),"fp":len(model)-len(found),"fn":len(labels)-len(found),"delays_s":found}
    return stats


def scenarios():
    cases={}
    for name,truth in TRUTH.items():
        cases[name]={}
        for tag,stride in FPS.items():
            verified=[GATE] if "scope" in name or name=="duplicate_packet" else []
            model=ShortEvidence("SIM",verified,episode_prefix=name,gate_sources={GATE.key:"SIM"})
            old=Presence() if tag=="R86_2" else None
            old_motion={}
            prev_active=False
            state=Totals()
            for n in range(345):
                t=n/30
                raw,gray,obscure=fixture(name,t)
                active=any(abs(center(r)[0]-old_motion.get(r["id"],(t,center(r)))[1][0])>4 for r in raw)
                if n%stride or (tag=="new_hybrid" and n%15 and not (active or prev_active)):
                    continue
                if old:
                    adapted=[]
                    for r in raw:
                        last,pt=old_motion.get(r["id"],(t,center(r)))
                        x,y=center(r)
                        dt=max(.1,t-last)
                        vx,vy=(x-pt[0])/dt,(y-pt[1])/dt
                        r=r|{"motion":"MOVING" if np.hypot(vx,vy)>12 else "PARKED","contact":[x,y],
                            "velocity_px_s":[vx,vy],"class":r["clazz"]}
                        adapted.append(r)
                    scene=cv.cvtColor(cv.resize(gray,(480,270)),cv.COLOR_GRAY2BGR)
                    out=old.step(n//15,adapted,scene)
                    state.update(v["presence"] for key in out for v in out[key])
                else:
                    state.update(model.step(t,raw,gray,obscure))
                for r in raw:
                    old_motion[r["id"]]=(t,center(r))
                prev_active=active
            if old:
                normalized={"VISIBLE_VACANCY":"POSITION_LEFT","FOV_EXIT_CANDIDATE":"FOV_EXIT"}
                seen_start={x["id"] for x in old.events if x["event"]=="PARK_START_CANDIDATE"}
                timeline=[{"time":x["tick"]/2,"state":normalized[x["event"]],"layer":"proxy"} for x in old.events if x["event"] in normalized]
                timeline.extend({"time":x["tick"]/2,"state":"PARKED","details":{"observed_arrival":True}} for x in old.events
                                if x["event"]=="PARK_COMPLETE_CANDIDATE" and x["id"] in seen_start)
            else:
                timeline=model.history
            result=evaluate_events(timeline,truth)
            if name=="duplicate_packet" and not old:
                same=Event(100,GATE.key,"IN","transport-retry","two_sided_crossing")
                test=Counter(18)
                assert test.ingest(same,{GATE.key})=="ACCEPTED"
                assert test.ingest(same,{GATE.key})=="DUPLICATE_EPISODE"
                assert test.current==19
            cases[name][tag]={"scores":result,"emitted":Totals(x["state"] for x in timeline),
                 "confirmed_scope_count_end":model.counter.current if not old else None,"state_observation_rows":state}
    shared=Counter(18)
    unique_sources={GATE.key:"SIM"}
    devices=[ShortEvidence(c,[GATE],shared,"repeat-views",unique_sources) for c in ("SIM","SECOND_VIEW")]
    for k in range(35):
        t=k/10
        rows,gray,obscure=fixture("verified_scope_entry",t)
        for d in devices:
            d.step(t,rows,gray,obscure)
    assert shared.current==19 and shared.entered==1
    assert not any(e["state"]=="SCOPE_ENTRY" for e in devices[1].history)
    return cases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    save(a.out,{"cases":scenarios(),"designated_gate_camera_duplicate_control":True,"scope":"Synthetic event matching with fixed tolerance [-0.65 s,+2.0 s]. Archived R86 class mapping uses pixel vacancy and camera exit hypotheses as comparison proxies. No legacy scope events."})
