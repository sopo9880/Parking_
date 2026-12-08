"""Known-truth lifecycle scenarios and same-video observation-drop stress."""
import argparse
from collections import defaultdict,Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from lifecycle import RULE, Lifecycle, footprint
from pipeline import jsonlines, load, save, policies
from track import VIEWS
from functional import replay as replay80

DURATIONS=RULE["stress_mask_seconds"]
METHODS=("A","B80","C2","C5","C8","C15","D","E","F")


def make(source,truth,x,y,appearance=1,near=True,width=38,height=25):
    box=[x-width/2,y-height/2,x+width/2,y+height/2]
    descriptor=np.zeros(24);descriptor[appearance]=1
    return {"id":str(source),"box":box,"contact":[x,y+height/2],"confidence":.91,"class":2,
            "appearance":descriptor.tolist(),"truth":str(truth),"polygon":None}


def graph_at(p):
    x,y=p
    return {"slots":[{"id":0,"center":[x,y+12.5],"vehicle_bbox_proxy":[x-19,y-12,x+19,y+13]}],
            "lane_nodes":[],"slot_neighbors":[],"directed_lane_edges":[],"slot_lane_links":[]}


def process(name,frames,graph,structure=None,glare=None,bgraph=None):
    frames=[[{k:v for k,v in row.items() if k!="truth"} for row in rows] for rows in frames]
    if name=="B80":
        timeline=replay80(frames,graph if bgraph is None else bgraph)
        return [{"observed":[r for r in rows if r["provenance"]=="observed"],
                 "estimated":[r for r in rows if r["provenance"]!="observed"],"unknown":[],
                 "exit_candidates":[]} for rows in timeline],[],{}
    engine=policies(name,graph,structure)
    timeline=[]
    for i,rows in enumerate(frames):
        timeline.append(engine.step(i,rows,None if glare is None else glare[i]))
    source_map={o["id"]:o["source"] for frame in timeline for o in frame["observed"]}
    return timeline,engine.events,source_map


def score(timeline,events,truth,truth_source,focus,missing,departed=None):
    keymap={};ever_by_true={};errors=[];wrong_links=0;switches=0;extra=0;miss=0
    restored=0;false_exits=0;unknown=0;candidate=0;ghost=[];confirmed_exit=None
    for t,frame in enumerate(timeline):
        expected=truth[t]
        accepted=frame["observed"]+frame["estimated"]
        kmap=[]
        for o in frame["observed"]:
            raw=str(o.get("source",o["id"]))
            p=truth_source[t].get(raw)
            if p is None:continue
            key=o["id"]
            if key in keymap and keymap[key]!=p:wrong_links+=1
            if p in ever_by_true and ever_by_true[p]!=key:switches+=1
            ever_by_true[p]=key;keymap[key]=p
        for o in accepted:
            code=o["id"]
            p=keymap.get(code)
            if p is None:p=str(o.get("truth",o.get("source",code)))
            kmap.append(p)
        counts=Counter(kmap); reference=Counter(expected)
        extra+=sum((counts-reference).values())
        miss+=sum((reference-counts).values())
        errors.append(len(accepted)-len(expected))
        unknown+=len(frame["unknown"]);candidate+=len(frame["exit_candidates"])
        if t in missing and focus and focus in counts:restored+=1
        if departed is not None and t>=departed and focus in counts:
            ghost.append(t-departed)
    # Rebuild identity at each transition instead of using the track's eventual label.
    past={}
    by_time=defaultdict(list)
    for e in events:
        if e.get("to")=="EXITED":by_time[e["frame"]].append(e)
    for t,o in enumerate(timeline):
        for v in o["observed"]:
            key=truth_source[t].get(str(v.get("source",v["id"])))
            if key is not None:past[v["id"]]=key
        for e in by_time[t]:
            who=past.get(e["id"])
            if who in truth[t]:false_exits+=1
            if who==focus and departed is not None and t>=departed and confirmed_exit is None:
                confirmed_exit=(t-departed)*.5
    e=np.asarray(errors)
    return {"frames":len(e),"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt((e**2).mean())),
            "exact_fraction":float((e==0).mean()),"missing":int(miss),"extra":int(extra),
            "recovery_fraction":restored/len(missing) if missing and focus else None,
            "id_switches":switches,"wrong_merges":wrong_links,"false_fov_exits":false_exits,
            "confirmed_fov_exit_delay_s":confirmed_exit,
            "ghost_duration_s":float((max(ghost)+1)*.5) if ghost else (0. if departed is not None else None),
            "unknown_object_ticks":unknown,"candidate_exit_ticks":candidate}


def make_scenario(kind,n):
    start=14;end=start+n;total=end+15
    frames=[];truth=[];links=[];focus="alpha";departed=None
    park=kind in ("park_cover","park_disappear_no_evidence","rekey_parked","long_park","structural_cover","parked_departure_unobserved")
    p=(140,124)
    g=graph_at(p) if park else {"slots":[]}
    structure=np.zeros((270,480),bool)
    if kind=="structural_cover":structure[113:140,127:155]=True
    if kind in ("exit","exit_then_replacement","edge_exit","edge_exit_then_replacement","parked_departure_unobserved"):departed=start
    for t in range(total):
        expected=set()
        if not departed or t<departed:
            expected.add(focus)
        if park:q=p
        elif departed:
            initial=296 if kind.startswith("edge_exit") else 291
            q=(initial+13*min(t,13),124)
        elif kind=="crossing":q=(90+min(t,27)*5.8,121)
        elif kind=="multi":q=(90+min(t,27)*5.4,116)
        else:q=(88+min(t,22)*5.4,124)
        visible=[]
        if focus in expected and not (start<=t<end):
            label="1"
            if t>=end and kind in ("rekey_parked","crossing","multi"):label="new-1"
            visible.append(make(label,focus,*q))
        if kind in ("park_cover","moving_cover","long_park") and start<=t<end:
            expected.add("occluder")
            visible.append(make("2","occluder",q[0]+5,q[1]+9,4,width=52,height=40))
        if kind=="crossing":
            expected.add("beta")
            if not start<=t<end:
                visible.append(make("2" if t<end else "new-2","beta",295-min(t,27)*5.4,130,1))
        if kind=="multi":
            expected.add("beta")
            visible.append(make("2","beta",300-min(t,27)*3.6,156,3))
        if kind in ("exit_then_replacement","edge_exit_then_replacement") and t>=start+2:
            expected.add("beta")
            visible.append(make("new-similar","beta",475-5*min(t-start-2,23),153,1))
        frames.append(visible); truth.append(expected); links.append({r["id"]:r["truth"] for r in visible})
    return frames,truth,links,g,structure,focus,set(range(start,end)) if departed is None else set(),departed


def synthetic(out):
    result={};cases=("park_cover","park_disappear_no_evidence","moving_cover","long_park",
                     "rekey_parked","structural_cover","exit","exit_then_replacement","edge_exit",
                     "edge_exit_then_replacement","parked_departure_unobserved","crossing","multi")
    events={}
    for kind in cases:
        ds=(15,30) if kind=="long_park" else DURATIONS if kind in ("park_cover","moving_cover") else (2,8)
        for gap in ds:
            frames,truth,links,g,struct,target,missing,departed=make_scenario(kind,round(gap*2))
            key=f"{kind}_{gap:g}s"
            results={}
            for method in METHODS:
                outp,event,_=process(method,frames,g,struct)
                results[method]=score(outp,event,truth,links,target,missing,departed)
                if method=="F" and key in ("exit_2s","park_cover_8s","edge_exit_2s","edge_exit_then_replacement_2s","parked_departure_unobserved_2s","crossing_8s"):
                    events[key]={"frames":frames,"events":event,"frame_outputs":outp}
            result[key]=results
    save(out/"synthetic.json",result)
    save(out/"synthetic-examples.json",events)


def scenes(base):
    by_id=defaultdict(dict)
    for frame,record in enumerate(base):
        if not (1300<=frame<1830 or 1880<=frame<2458):continue
        for r in record["rows"]:
            by_id[str(r["id"])][frame]=r
    options=defaultdict(list)
    for ident,stream in by_id.items():
        for t in sorted(stream)[8::7]:
            if not all(i in stream for i in range(t-8,t+2)):continue
            past=np.array([footprint(stream[i]) for i in range(t-8,t)])
            dis=np.linalg.norm(past[-1]-past[0])
            state="parked" if np.max(np.linalg.norm(past-past[0],axis=1))<=5 else ("moving" if dis>=14 else "")
            if state:options[state].append((t,ident,stream))
    q=[]
    for status in ("parked","moving"):
        for gap in DURATIONS:
            n=round(gap*2)
            found=[]
            for t,ident,r in options[status]:
                if ident in {r[1] for r in found} or not all(i in r for i in range(t,t+n+2)):continue
                if not (1300<=t-12<t+n+8<1830 or 1880<=t-12<t+n+8<2458):continue
                found.append((t,ident))
                if len(found)>=3:break
            q.extend((status,gap,t,ident) for t,ident in found)
    return q


def real(args,out):
    results={};selected={}
    for tile in VIEWS:
        p=args.lifecycle/tile
        base=list(jsonlines(p/"enhanced-input.jsonl"))
        g=load(p/"graph.json")
        bgraph=load(args.r80/"topology"/tile/"graph.json")
        with np.load(p/"structure.npz",allow_pickle=False) as array:
            struct=array["structure"]
        inputs=scenes(base)
        results[tile]=[]
        for status,gap,t,target in inputs:
            n=round(gap*2)
            tg=t-12
            reference=[r["rows"] for r in base[tg:t+n+8]]
            missing=set(range(12,12+n))
            frames=[[r for r in rows if not (j in missing and str(r["id"])==target)] for j,rows in enumerate(reference)]
            glaze=[r["glare"] for r in base[tg:t+n+8]]
            gt=[{str(r["id"]) for r in rows} for rows in reference]
            identities=[{str(r["id"]):str(r["id"]) for r in rows} for rows in frames]
            measured={}
            for method in METHODS:
                timeline,event,_=process(method,frames,g,struct,glaze,bgraph)
                measured[method]=score(timeline,event,gt,identities,target,missing)
            results[tile].append({"motion_from_prefix":status,"gap_s":gap,"frame":t,"reference_id":target,
                                  "methods":measured})
            if gap==2 and status=="parked" and tile not in selected:
                original=next(r for r in base[t]["rows"] if str(r["id"])==target)
                selected[tile]={"frame":t,"id":target,"box":original["box"],"gap_frames":4}
        print(f"{tile} | {len(results[tile])} sealed real-observation dropout cases",flush=True)
    save(out/"real-detection-dropout.json",results)
    save(out/"image-cases.json",selected)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("lifecycle","r80","output"):parser.add_argument(k,type=Path)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    synthetic(a.output)
    real(a,a.output)
    save(a.output/"elapsed.json",{"elapsed_seconds":perf_counter()-start})
