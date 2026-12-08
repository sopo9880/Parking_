"""Build and evaluate separate image-space parking graphs for each camera."""
import argparse
from collections import defaultdict, Counter, deque
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from assess import load, read_image
from collect80 import PROTOCOL, VIEWS, WINDOWS, dump
from motion import read_tracks
from reconstruct import caption, image_write

CFG=PROTOCOL["functional"]
STRIDE=CFG["grid_px"]


def point(row):
    if row["contact"] is not None:return row["contact"]
    x1,_,x2,y2=row["box"]
    # Box bottom is only an image-space fallback, tagged in the source row.
    return [(x1+x2)*.5,y2]


def windows(name):
    return [(w,int(a*2),int(b*2)) for w,a,b in WINDOWS if w.startswith(name)]


def within(rows,ranges):
    return [r for r in rows if any(a<=r["frame"]<b for _,a,b in ranges)]


def dwell(ret):
    detections=[]
    min_steps=int(CFG["min_dwell_sec"]*2)
    max_radius=CFG["dwell_radius_px"]
    for ident,rows in ret.items():
        pts=np.asarray([point(r) for r in rows])
        run=[]
        for i,row in enumerate(rows):
            if run and (row["frame"]-rows[run[-1]]["frame"]>2 or
                        np.linalg.norm(pts[i]-np.median(pts[run[-12:]],axis=0))>max_radius):
                if len(run)>=min_steps:detections.append((ident,[rows[j] for j in run],pts[run]))
                run=[]
            run.append(i)
        if len(run)>=min_steps:detections.append((ident,[rows[j] for j in run],pts[run]))
    return detections


def graph_for(ret,floor):
    graph_slots=[]
    for ident,boxes,uv in dwell(ret):
        center=np.median(uv,axis=0)
        box=np.median([r["box"] for r in boxes],axis=0)
        x,y=np.rint(center).astype(int)
        if not (9<x<471 and 9<y<261):
            continue
        # Dwell nodes can coincide with hidden ground. Require neighboring visible floor,
        # rather than pretending the ground under a parked car was observed.
        near=floor[max(0,y-14):min(y+15,270),max(0,x-18):min(x+19,480)].mean()
        if near<.10:continue
        possible=[s for s in graph_slots if np.linalg.norm(center-s["center"])<=
                  min(15,max(6,(box[2]-box[0])*.23))]
        if possible:
            match=min(possible,key=lambda s:np.linalg.norm(center-s["center"]))
            match["source_ids"]=sorted(set(match["source_ids"]+[ident]))
            match["dev_dwell_observations"]+=len(boxes)
        else:
            graph_slots.append({"id":len(graph_slots),"center":center.tolist(),"vehicle_bbox_proxy":box.tolist(),
                                "source_ids":[ident],"dev_dwell_observations":len(boxes),
                                "nearby_visible_floor_fraction":float(near),"type":"parking_like_dwell_candidate"})
    roads=defaultdict(set)
    arrows=defaultdict(set)
    for ident,rows in ret.items():
        u=np.array([point(r) for r in rows])
        for i in range(4,len(rows)):
            if rows[i]["frame"]-rows[i-4]["frame"]>8 or not 11<=np.linalg.norm(u[i]-u[i-4])<=65:
                continue
            a,b=(tuple(np.rint(pt/STRIDE).astype(int).tolist()) for pt in (u[i-4],u[i]))
            x,y=np.rint(u[i]).astype(int)
            if not (0<=x<480 and 0<=y<270 and floor[y,x]):continue
            roads[b].add(ident)
            if a!=b:arrows[(a,b)].add(ident)
    lanes={k:i for i,k in enumerate(sorted(k for k in roads if len(roads[k])>=CFG["min_distinct_ids_for_lane"]))}
    road_nodes=[{"id":i,"center":[k[0]*STRIDE,k[1]*STRIDE],"dev_track_ids":len(roads[k])} for k,i in lanes.items()]
    road_edges=[{"from":lanes[a],"to":lanes[b],"distinct_dev_ids":len(ids)}
                for (a,b),ids in arrows.items() if a in lanes and b in lanes and len(ids)>=2]
    adj=[]
    for i,a in enumerate(graph_slots):
        x=np.array(a["center"])
        others=sorted((np.linalg.norm(x-b["center"]),j) for j,b in enumerate(graph_slots) if i!=j)
        for distance,j in others[:2]:
            if distance<=78 and [j,i] not in adj:adj.append([i,j])
    links=[]
    for i,s in enumerate(graph_slots):
        candidates=sorted((np.linalg.norm(np.asarray(s["center"])-n["center"]),n["id"]) for n in road_nodes)
        if candidates and candidates[0][0]<64:links.append([i,candidates[0][1]])
    return {"coordinate_system":"panel pixels and graph connectivity","slots":graph_slots,
            "slot_neighbors":adj,"lane_nodes":road_nodes,"directed_lane_edges":road_edges,"slot_lane_links":links,
            "layout_accuracy":None}


def associate(row,graph):
    uv=np.array(point(row))
    nearby=[]
    for s in graph["slots"]:
        distance=np.linalg.norm(uv-s["center"])
        width=s["vehicle_bbox_proxy"][2]-s["vehicle_bbox_proxy"][0]
        if distance<=max(7,min(17,.29*width)):nearby.append((distance,s["id"]))
    return min(nearby)[1] if nearby else None


def replay(frames,graph):
    age=round(CFG["max_inferred_gap_s"]*2)
    observed_time=round(CFG["dwell_observed_min_s"]*2)
    history=defaultdict(lambda:deque(maxlen=observed_time))
    state={}
    output=[]
    for time, rows in enumerate(frames):
        seen={}
        active={}
        for r in rows:
            s=associate(r,graph)
            if s is not None:
                seen[s]=r["id"]
            active[r["id"]]=r
            h=history[r["id"]]
            if h and (h[-1][0]!=time-1 or h[-1][1]!=s):
                h.clear()
            h.append((time,s,point(r)))
            if s is not None and len(h)>=observed_time:
                pts=np.array([q[2] for q in h])
                if np.max(np.linalg.norm(pts-pts[0],axis=1))<=CFG["dwell_radius_px"]:
                    state[s]=(time,r)
        for s,(t,r) in list(state.items()):
            if time-t>age or (s in seen and seen[s]!=r["id"]) or (
                    r["id"] in active and associate(active[r["id"]],graph)!=s):
                del state[s]
        inferred=[]
        for s,(t,r) in state.items():
            if s not in seen and r["id"] not in active:
                inferred.append({**r,"frame":time,"slot":s,"provenance":"inferred_stationary","last_observed":t})
        output.append([dict(r,provenance="observed") for r in rows]+inferred)
    return output


def gap_challenge(frames,ret,graph):
    truth=[list(row) for row in frames]
    masked=[list(row) for row in frames]
    events=[]
    chosen=set()
    for ident,rows,uv in dwell(ret):
        if ident in chosen or associate(rows[0],graph) is None:continue
        for duration,offset in zip(CFG["masked_gap_lengths_s"], (7,15,26)):
            n=duration*2
            sub=rows[offset:offset+n]
            if len(sub)!=n or sub[-1]["frame"]-sub[0]["frame"]!=n-1:continue
            if any(associate(x,graph)!=associate(rows[0],graph) for x in sub):continue
            for r in sub:
                t=r["frame"]
                masked[t]=[x for x in masked[t] if x["id"]!=ident]
            events.append({"id":ident,"frame_start":sub[0]["frame"],"duration":duration,
                           "slot_candidate":associate(rows[0],graph)})
        chosen.add(ident)
    candidate=replay(masked,graph)
    touched={t for item in events for t in range(item["frame_start"],item["frame_start"]+item["duration"]*2)}
    # All validation frames remain in the overall denominator so false insertions count.
    active=sorted({r["frame"] for group in ret.values() for r in group}|touched)
    def compare(r):
        error=np.array([len(r[t])-len(truth[t]) for t in active],dtype=float)
        baseline_ids=[Counter(x["id"] for x in r[t]) for t in active]
        true_ids=[Counter(x["id"] for x in truth[t]) for t in active]
        missing=sum(sum((a-b).values()) for a,b in zip(true_ids,baseline_ids))
        extras=sum(sum((b-a).values()) for a,b in zip(true_ids,baseline_ids))
        return {"count_MAE":float(np.abs(error).mean()) if len(error) else None,
                "count_RMSE":float(np.sqrt(np.mean(error**2))) if len(error) else None,
                "window_missing_observations":missing,"window_extra_observations":extras}
    successes={}
    for ev in events:
        ident=ev["id"]
        good=sum(any(x["id"]==ident for x in candidate[t])
                 for t in range(ev["frame_start"],ev["frame_start"]+ev["duration"]*2))
        successes.setdefault(ev["duration"],[]).append(good/(ev["duration"]*2))
    return {"reference":"Unmasked detector relay, not human truth",
            "events":events,"active_validation_frames":len(active),"dropped_frames_unique":len(touched),
            "baseline":compare(masked),"functional":compare(candidate),
            "recalled_masked_fraction_by_gap_s":{str(k):float(np.mean(v)) for k,v in successes.items()},
            "identity_switches_gt":None,"true_count_mae":None,"true_count_rmse":None}, candidate


def synthetic_cases():
    # Isolate causal behavior with known stationary presence and known exits.
    # Neither test feeds the hidden state to the tracker.
    g={"slots":[{"id":0,"center":[90.,100.],"vehicle_bbox_proxy":[70.,69.,110.,100.]}]}
    make=lambda t:{"id":1,"frame":t,"box":[70.,69.,110.,100.],"contact":[90.,100.]}
    result={}
    for name,truthstop,hidden_sizes in (("vehicle_stays",48,[4,8,16]),("confirmed_departure",15,[0])):
        for n in hidden_sizes:
            known=[int(t<truthstop) for t in range(48)]
            frames=[[make(t)] if known[t] and not (15<=t<15+n) else [] for t in range(48)]
            tracked=replay(frames,g)
            key=f"{name}_{n/2:g}s"
            result[key]={}
            for title,stage in (("baseline",frames),("functional",tracked)):
                errors=np.asarray([len(row)-truth for row,truth in zip(stage,known)])
                result[key][title]={"mae":float(np.abs(errors).mean()),"rmse":float(np.sqrt((errors**2).mean())),
                                    "missing":int(-errors[errors<0].sum()),"extra":int(errors[errors>0].sum())}
    return result


def plot_graph(base,graph):
    layer=base.copy()
    nodes={n["id"]:n["center"] for n in graph["lane_nodes"]}
    for e in graph["directed_lane_edges"]:
        cv.arrowedLine(layer,tuple(nodes[e["from"]]),tuple(nodes[e["to"]]),(98,210,233),1,cv.LINE_AA,tipLength=.20)
    for s in graph["slots"]:
        x,y=np.rint(s["center"]).astype(int)
        cv.circle(layer,(x,y),6,(89,225,133),2,cv.LINE_AA)
        cv.putText(layer,f"S{s['id']}",(x+6,y-4),0,.41,(199,251,202),1)
    for a,b in graph["slot_neighbors"]:
        p,q=(tuple(np.rint(graph["slots"][i]["center"]).astype(int)) for i in (a,b))
        cv.line(layer,p,q,(126,179,113),1,cv.LINE_AA)
    return layer


def run(args):
    begin=perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    tracks=read_tracks(args.r79/"tracks/observations.jsonl")
    results={}
    for tile in VIEWS:
        p=args.output/tile;p.mkdir()
        masks=[]
        for w,_,_ in windows("dev"):
            with np.load(args.r78/"analysis/dev"/w/tile/"reconstruction.npz") as r:
                masks.append(r["semantic_floor"])
        floor=np.logical_or.reduce(masks)
        dev={i:within(rows,windows("dev")) for i,rows in tracks[tile].items()}
        val={i:within(rows,windows("val")) for i,rows in tracks[tile].items()}
        graph=graph_for(dev,floor)
        dump(p/"graph.json",graph)
        total=2461
        validation=[[] for _ in range(total)]
        for rows in val.values():
            for r in rows:validation[r["frame"]].append(r)
        estimate, _=gap_challenge(validation,val,graph)
        actual=[[] for _ in range(total)]
        for rows in tracks[tile].values():
            for r in rows:actual[r["frame"]].append(r)
        published=replay(actual,graph)
        dump(p/"replay.json",published)
        base=read_image(args.r78/"analysis/dev/dev2"/tile/"static-background.png")
        image_write(p/"graph.png",caption(plot_graph(base,graph),"Image-space dwell and route candidates"))
        with np.load(args.r78/"analysis/dev/dev2"/tile/"reconstruction.npz") as r:
            unknown=~r["visible"]
            image_write(p/"unknown.png",unknown.astype(np.uint8)*255)
        estimate.update(slot_candidates=len(graph["slots"]),lane_nodes=len(graph["lane_nodes"]),
                        directed_edges=len(graph["directed_lane_edges"]),slot_adjacencies=len(graph["slot_neighbors"]),
                        dev_unknown_fraction=float(unknown.mean()),
                        heldout_linked_observations=sum(associate(r,graph) is not None for rr in val.values() for r in rr),
                        observed_rows=sum(len(x) for x in actual),
                        inferred_rows=sum(sum(r["provenance"]=="inferred_stationary" for r in x) for x in published))
        results[tile]=estimate
        print(f"{tile}: {len(graph['slots'])} dwell nodes and {len(graph['directed_lane_edges'])} lane edges",flush=True)
    dump(args.output/"metrics.json",{"views":results,"synthetic":synthetic_cases(),"seconds":perf_counter()-begin})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("r78","r79","output"):p.add_argument(name,type=Path)
    run(p.parse_args())
