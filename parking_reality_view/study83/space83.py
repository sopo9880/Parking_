"""Build a camera-local functional map from observed visits, routes and image structures."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
import warnings

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN,HDBSCAN

from frames82 import VIEWS,image_write,save
from observe83 import RULE,load,stream

W,H=480,270
SPACE=RULE["space"]
PARTS={"offline":"all","initial":"initial_only","later_a":"later_a","later_b":"later_b"}
R78_WINDOWS={"offline":("dev/dev1","dev/dev2","validation/val1","validation/val2"),
             "initial":("dev/dev1",),"later_a":("validation/val1",),"later_b":("validation/val2",)}
MOTOR={2,3,5,7}
CELL=24


def center(box):
    p=np.asarray(box,dtype=float)
    return np.array([(p[0]+p[2])/2,p[3]])


def xy(box):
    p=np.asarray(box,dtype=float)
    return (p[:2]+p[2:])/2


def scale(box):
    return max(12.,float(np.sqrt(np.prod(np.asarray(box[2:])-box[:2]))))


def dist(a,b):
    return float(np.linalg.norm(np.asarray(a)-b))


def tracks(sequence):
    result=defaultdict(list)
    for row in sequence:
        for v in row["input"]:
            if v["class"] not in MOTOR or v["confidence"]<.33:
                continue
            t=row["frame"]
            series=result[v["id"]]
            smooth=np.zeros(2)
            if series and 0<t-series[-1][0]<=3:
                before,previous=series[-1]
                velocity=(center(v["box"])-center(previous["box"]))/(.5*(t-before))
                smooth=.45*np.asarray(previous["motion_vector"])+.55*velocity
            series.append((t,{**v,"motion_vector":smooth.tolist(),"speed_px_s":float(np.linalg.norm(smooth))}))
    return result


def stationary(track):
    """Keep observed fragments with low scale-relative speed and stable contact."""
    groups=[]
    current=[]
    for t,row in track:
        if current:
            before,prev=current[-1]
            median=np.median([center(r["box"]) for _,r in current[-10:]],axis=0)
            threshold=max(3.7,.14*scale(row["box"]))
            if (t-before>4 or dist(center(row["box"]),median)>threshold or
                dist(xy(row["box"]),xy(prev["box"]))>max(2.8,.13*scale(row["box"]))):
                groups.append(current)
                current=[]
        current.append((t,row))
    if current:
        groups.append(current)
    return [group for group in groups if (group[-1][0]-group[0][0]+1)/2>=SPACE["minimum_dwell_seconds"]
            and len(group)>=.67*(group[-1][0]-group[0][0]+1)]


def visits(track_map):
    out=[]
    for identity,track in track_map.items():
        for group in stationary(track):
            pivot=np.median([r["box"] for _,r in group],axis=0)
            start,end=group[0][0],group[-1][0]
            spot=center(pivot)
            before=[center(r["box"]) for t,r in track if start-14<=t<start-3]
            after=[center(r["box"]) for t,r in track if end+3<t<=end+14]
            entries=[x for x in (before,after) if len(x)>=3 and dist(np.median(x,axis=0),spot)>.32*scale(pivot)]
            approach=[np.median(x,axis=0).tolist() for x in entries]
            existing=next((x for x in out if x["id"]==identity and dist(x["center"],spot)<.50*scale(pivot)),None)
            detail={"id":identity,"center":spot.tolist(),"box":pivot.tolist(),"seconds":(end-start+1)/2,
                    "start":start,"end":end,"approach":approach,"score":float(np.median([r["confidence"] for _,r in group]))}
            if existing:
                if detail["seconds"]>existing["seconds"]:
                    existing.update(detail)
            else:
                out.append(detail)
    return out


def route(track_map):
    cells=defaultdict(set)
    edges=defaultdict(set)
    borders=defaultdict(set)
    heat=np.zeros((H,W),np.float32)
    per_id={}
    active=[]
    for identity,track in track_map.items():
        chunks=[]
        seq=[]
        def end():
            if len(seq)>=4 and dist(seq[0],seq[-1])>=SPACE["minimum_moving_track_span_px"]:
                chunks.append(list(seq))
            seq.clear()
        for i,(t,v) in enumerate(track):
            if i==0:
                continue
            pt=center(v["box"])
            old, p=track[i-1]
            span=dist(center(p["box"]),pt)
            velocity=float(v.get("speed_px_s",0))
            if (t-old<=3 and span<max(36,scale(v["box"])*.86) and
                    velocity>max(5,.15*scale(v["box"])) and span>.65):
                if not seq:
                    seq.append(center(p["box"]))
                seq.append(pt)
            else:
                end()
        end()
        per_id[identity]=len(chunks)
        witness=np.zeros((H,W),np.uint8)
        for seg in chunks:
            previous=None
            active.append((identity,[x.tolist() for x in seg]))
            for pt in seg:
                x,y=np.clip(pt,[0,0],[W-1,H-1]).astype(int)
                cell=(int(x//CELL),int(y//CELL))
                cells[cell].add(identity)
                if previous is not None and previous!=cell:
                    edges[previous,cell].add(identity)
                previous=cell
                cv.circle(witness,(x,y),7,1,-1)
            for pt,label in ((seg[0],"arrival"),(seg[-1],"departure")):
                x,y=pt
                delta,side=min(zip([x,W-x,y,H-y],("left","right","top","bottom")))
                if delta<=22:
                    borders[side,label].add(identity)
        heat+=witness
    checked={c:members for c,members in cells.items() if len(members)>=SPACE["min_independent_route_tracks"]}
    keys={c:i for i,c in enumerate(sorted(checked))}
    nodes=[{"id":i,"center":[min(W-2,x*CELL+CELL//2),min(H-2,y*CELL+CELL//2)],
            "distinct_tracks":len(checked[x,y])} for (x,y),i in keys.items()]
    links=[{"from":keys[p],"to":keys[q],"distinct_tracks":len(ids)}
           for (p,q),ids in edges.items() if p in keys and q in keys and len(ids)>=2]
    repeated=np.zeros((H,W),np.uint8)
    for n in nodes:
        cv.circle(repeated,tuple(n["center"]),CELL//2,1,-1)
    for e in links:
        cv.line(repeated,tuple(nodes[e["from"]]["center"]),tuple(nodes[e["to"]]["center"]),1,13)
    events=[{"edge":key[0],"direction":key[1],"distinct_tracks":len(ids),"status":"IMAGE_BORDER_ROUTE_CANDIDATE"}
            for key,ids in sorted(borders.items())]
    return {"lane_nodes":nodes,"directed_lane_edges":links,"border_paths":events,"movement_fragments":len(active),
            "track_fragment_counts":per_id},heat,repeated.astype(bool),active


def minimal_scene(r78,tile,part):
    known=np.zeros((H,W),bool)
    floor=known.copy()
    wall=known.copy()
    column=known.copy()
    for path in R78_WINDOWS[part]:
        with np.load(r78/"analysis"/path/tile/"reconstruction.npz") as data:
            visibility=data["visible"].astype(bool)
            known|=visibility
            floor|=data["semantic_floor"].astype(bool)&visibility
            wall|=(data["labels"]==2)&visibility
            column|=(data["labels"]==3)&visibility
    return known,floor,wall,column


def assemble_background(video,records):
    cap=cv.VideoCapture(str(video))
    images=[]
    allowed=[]
    try:
        for r in records[::max(1,len(records)//26)]:
            cap.set(cv.CAP_PROP_POS_FRAMES,r["frame"])
            ok,im=cap.read()
            if not ok:
                raise OSError(f"Could not sample {video.name} frame {r['frame']}")
            mask=np.full((H,W),True)
            for d in r["direct"]:
                a,b,c,e=np.rint(d["box"]).astype(int)
                mask[max(0,b-2):min(H,e+3),max(0,a-2):min(W,c+3)]=False
            images.append(im)
            allowed.append(mask)
    finally:
        cap.release()
    keep=np.stack(allowed)
    n=keep.sum(axis=0)
    data=np.stack(images).astype(np.float32)
    data[~keep]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        median=np.nanmedian(data,axis=0)
        variation=np.nanmedian(np.abs(data-median),axis=0).mean(axis=2)
    visible=(n>=3)&(variation<=14)
    result=np.where(visible[:,:,None],median,0).astype(np.uint8)
    return result,visible,images[0]


def line_candidates(image,known,floor):
    gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    ridge=cv.subtract(gray,cv.GaussianBlur(gray,(0,0),4))
    lab=cv.cvtColor(image,cv.COLOR_BGR2HSV)
    eligible=known & floor & ((lab[:,:,1]<71)|(lab[:,:,0]<35))
    result=cv.createLineSegmentDetector().detect(gray)[0]
    if result is None:
        return []
    lines=[]
    for a,b,c,d in np.asarray(result).reshape(-1,4):
        length=dist([a,b],[c,d])
        if length<17:
            continue
        x,y=np.rint(np.linspace([a,b],[c,d],16)).astype(int).T
        x=np.clip(x,0,W-1);y=np.clip(y,0,H-1)
        grade=float((eligible[y,x] & (ridge[y,x]>=7)).mean())
        if grade<.48:
            continue
        vector=np.asarray([c-a,d-b])/length
        lines.append({"points":[float(x) for x in (a,b,c,d)],"vector":vector.tolist(),"length":length,"grade":grade})
    return sorted(lines,key=lambda z:z["length"]*z["grade"],reverse=True)[:65]


def parallel_pairs(lines):
    output=[]
    for a,b in combinations(lines,2):
        u=np.asarray(a["vector"])
        v=np.asarray(b["vector"])
        if abs(float(u@v))<.965:
            continue
        p=np.asarray(a["points"]).reshape(2,2)
        q=np.asarray(b["points"]).reshape(2,2)
        if u@v<0:
            q=q[::-1]
        delta=q.mean(axis=0)-p.mean(axis=0)
        gap=abs(float(delta@[-u[1],u[0]]))
        size=(a["length"]+b["length"])/2
        if not max(8,.18*size)<=gap<=min(70,1.30*size) or abs(delta@u)>.34*size:
            continue
        spot=(p.mean(axis=0)+q.mean(axis=0))/2
        if any(dist(spot,c["center"])<max(9,.50*gap) for c in output):
            continue
        poly=np.vstack([p,q[::-1]])
        if not cv.isContourConvex(poly.astype(np.float32)):
            continue
        output.append({"center":spot.tolist(),"polygon":poly.tolist(),"line_gap":gap,"line_grade":min(a["grade"],b["grade"])})
    return output


def slot_clusters(stationary_visits,lanes,algorithm):
    accepted=[]
    lane_nodes=lanes["lane_nodes"]
    for v in stationary_visits:
        n=any(dist(v["center"],r["center"])<12 for r in lane_nodes)
        if v["seconds"]>=SPACE["sustained_dwell_seconds"] or not n or v["approach"]:
            accepted.append(v)
    if not accepted:
        return []
    pts=np.asarray([q["center"] for q in accepted])
    sc=np.asarray([scale(q["box"]) for q in accepted])
    d=np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=-1)/np.sqrt(sc[:,None]*sc[None,:])
    if algorithm=="HDBSCAN" and len(accepted)>=3:
        labels=HDBSCAN(min_cluster_size=2,min_samples=2,metric="precomputed",allow_single_cluster=False,copy=True).fit_predict(d)
    else:
        labels=DBSCAN(eps=SPACE["dbscan_eps_vehicle_scales"],min_samples=2,metric="precomputed").fit_predict(d)
    groups=defaultdict(list)
    for k,q in zip(labels,accepted,strict=True):
        if k>=0:
            groups[int(k)].append(q)
        elif q["seconds"]>=SPACE["sustained_dwell_seconds"] and q["score"]>=.44:
            groups[-len(groups)-1].append(q)
    result=[]
    for members in sorted(groups.values(),key=lambda rs:-sum(x["seconds"] for x in rs)):
        pts=np.asarray([v["center"] for v in members])
        box=np.median([x["box"] for x in members],axis=0)
        middle=np.median(pts,axis=0)
        box_side=max(12,box[2]-box[0])
        if any(dist(middle,r["center"])<.32*min(box_side,r["box_width"]) for r in result):
            continue
        x,y=middle
        approach=[a for d in members for a in d["approach"]]
        offsets=np.array(approach)-middle if approach else np.empty((0,2))
        angle=None
        if len(offsets):
            unit=offsets/np.maximum(np.linalg.norm(offsets,axis=1)[:,None],.01)
            q=np.mean(np.exp(2j*np.arctan2(unit[:,1],unit[:,0])))
            if abs(q)>.64:
                angle=float(np.angle(q)/2)
        result.append({"id":len(result),"center":middle.tolist(),"vehicle_bbox_proxy":box.tolist(),"box_width":box_side,
                       "distinct_tracks":len({d["id"] for d in members}),"n_visits":len(members),
                       "dwell_seconds":sum(d["seconds"] for d in members),"visual_axis_rad":angle,
                       "trajectory_evidence":len(approach),"source_visits":members})
    return result


def footprint(slot):
    x,y=slot["center"]
    w=slot["box_width"]
    h=max(7,min(48,.51*(slot["vehicle_bbox_proxy"][3]-slot["vehicle_bbox_proxy"][1])))
    a=slot["visual_axis_rad"]
    if a is not None:
        rect=((x,y-h*.25),(min(w,110),h),float(np.rad2deg(a)))
        hull=cv.boxPoints(rect)
    else:
        hull=np.asarray([[x-.45*w,y-h],[x+.45*w,y-h],[x+.48*w,y+h*.25],[x-.48*w,y+h*.25]])
    return np.clip(hull,[0,0],[W-1,H-1]).tolist()


def enrich(slots,pairs,floor,repeated,graph):
    combined=[]
    assigned=set()
    for slot in slots:
        x,y=np.rint(slot["center"]).astype(int)
        surrounding=floor[max(0,y-8):min(y+9,H),max(0,x-9):min(x+10,W)]
        floor_share=float(surrounding.mean()) if surrounding.size else 0.
        eligible=[(dist(q["center"],slot["center"]),i,q) for i,q in enumerate(pairs) if i not in assigned]
        near=min(eligible,default=None,key=lambda item:item[0])
        has_line=near is not None and near[0]<=max(13,.34*slot["box_width"])
        if has_line:
            assigned.add(near[1])
        n=slot["distinct_tracks"]
        typ="SUPPORTED_CANDIDATE" if (has_line and floor_share>=.30) or (n>=2 and floor_share>=.35) else "DWELL_CANDIDATE"
        combined.append({**slot,"kind":typ,"polygon":near[2]["polygon"] if has_line else footprint(slot),
            "floor_fraction_near":floor_share,"marking":bool(has_line),
            "confidence":min(.94,.33+.14*(n>=2)+.16*has_line+.13*(floor_share>=.30)+.07*(slot["trajectory_evidence"]>0))})
    for i,q in enumerate(pairs):
        if i in assigned:
            continue
        x,y=np.clip(np.rint(q["center"]),[0,0],[W-1,H-1]).astype(int)
        poly=np.zeros((H,W),np.uint8)
        cv.fillConvexPoly(poly,np.rint(q["polygon"]).astype(np.int32),1)
        share=float(floor[poly>0].mean()) if poly.any() else 0
        if share>=.62 and not repeated[y,x] and q["line_grade"]>=.58:
            width=max(q["line_gap"],16)
            combined.append({"id":len(combined),"center":q["center"],"kind":"LINE_CANDIDATE",
                "polygon":q["polygon"],"confidence":.40,"floor_fraction_near":share,"marking":True,
                "box_width":width,"vehicle_bbox_proxy":[float(x-width/2),int(y-12),float(x+width/2),int(y+6)],
                "distinct_tracks":0,"dwell_seconds":0,"n_visits":0,"trajectory_evidence":0,
                "visual_axis_rad":None,"source_visits":[]})
    return combined


def associations(slots,graph):
    neighbor=[]
    exits=[]
    for a,b in combinations(slots,2):
        ratio=dist(a["center"],b["center"])/max(min(a["box_width"],b["box_width"]),15)
        if .32<=ratio<=1.55:
            neighbor.append([a["id"],b["id"]])
    for s in slots:
        if not s["trajectory_evidence"]:
            continue
        marks=[x for v in s["source_visits"] for x in v["approach"]]
        near=[(dist(x,n["center"]),n["id"]) for x in marks for n in graph["lane_nodes"]]
        if near and min(near)[0]<35:
            exits.append([s["id"],min(near)[1]])
    return neighbor,exits


def compare(a,b):
    if not a or not b:
        return {"counts":[len(a),len(b)],"matched":0,"fraction_symmetric":0.0,"center_median_px":None}
    px=np.asarray([[dist(x["center"],y["center"]) for y in b] for x in a])
    widths=np.asarray([[min(x.get("box_width",45),y.get("box_width",45)) for y in b] for x in a])
    okay=px<=np.maximum(8,SPACE["registration_center_match_vehicle_scales"]*widths)
    i,j=linear_sum_assignment(np.where(okay,px,10000))
    result=[px[x,y] for x,y in zip(i,j) if okay[x,y]]
    return {"counts":[len(a),len(b)],"matched":len(result),"fraction_symmetric":2*len(result)/(len(a)+len(b)),
            "center_median_px":float(np.median(result)) if result else None}


def heatmap(image,heat,path):
    if heat.any():
        heat=cv.GaussianBlur(heat,(0,0),4)
        color=cv.applyColorMap(np.uint8(255*np.sqrt(heat/heat.max())),cv.COLORMAP_TURBO)
        mixed=cv.addWeighted(image,.54,color,.46,0)
        heat_image=np.where((heat>.015*heat.max())[:,:,None],mixed,image)
    else:
        heat_image=image
    image_write(path,heat_image)


def one(a,tile,sequence,part):
    lo,hi=RULE["timeline"][PARTS[part]]
    selected=[r for r in sequence if lo<=r["frame"]<hi]
    source_tracks=tracks(selected)
    graph,move,repeated,paths=route(source_tracks)
    parking=visits(source_tracks)
    db=slot_clusters(parking,graph,"DBSCAN")
    hd=slot_clusters(parking,graph,"HDBSCAN")
    known,floor,wall,column=minimal_scene(a.r78,tile,part)
    image,visible,source=assemble_background(a.r79/"tracks"/f"{tile}-raw.mp4",selected)
    lines=line_candidates(image,visible,floor)
    pairs=parallel_pairs(lines)
    slots=enrich(db,pairs,floor,repeated,graph)
    neighbors,links=associations(slots,graph)
    built_mask=(visible&floor)|(repeated&known)
    unknown=~(built_mask|(visible&(column|wall)))
    folder=a.output/tile/part
    folder.mkdir(parents=True,exist_ok=True)
    marks=source.copy()
    for slot in slots:
        pts=np.rint(slot["polygon"]).astype(np.int32)
        hues={"SUPPORTED_CANDIDATE":(170,235,114),"DWELL_CANDIDATE":(74,202,244),"LINE_CANDIDATE":(218,130,216)}
        cv.polylines(marks,[pts],True,hues[slot["kind"]],1,cv.LINE_AA)
        cv.putText(marks,f"S{slot['id']+1}",tuple(np.rint(slot["center"]).astype(int)),cv.FONT_HERSHEY_SIMPLEX,.39,hues[slot["kind"]],1,cv.LINE_AA)
    paint=image.copy()
    for q in lines:
        p=q["points"]
        cv.line(paint,tuple(np.rint(p[:2]).astype(int)),tuple(np.rint(p[2:]).astype(int)),(48,221,237),1,cv.LINE_AA)
    heat=np.zeros((H,W),np.float32)
    for x in parking:
        px,py=np.clip(np.rint(x["center"]),[0,0],[W-1,H-1]).astype(int)
        heat[py,px]+=min(45,x["seconds"])
    heatmap(source,heat,folder/"dwell.png")
    heatmap(source,move,folder/"movement.png")
    image_write(folder/"parking-candidates.png",marks)
    image_write(folder/"observed-line-proxies.png",paint)
    image_write(folder/"background.png",image)
    image_write(folder/"witness-mask.png",np.uint8(~unknown)*255)
    np.savez_compressed(folder/"masks.npz",floor=built_mask,static=(column|wall)&visible,wall=wall&visible,column=column&visible,
                        unknown=unknown,observed_floor=visible&floor,motion=repeated,visible=visible)
    result={"camera":tile,"partition":part,"sample_tick_range":[lo,hi],
            "coordinate_system":"image pixels / normalized graphics only","floor_support_fraction":float((visible&floor).mean()),
            "observed_fraction":float(visible.mean()),"unknown_fraction":float(unknown.mean()),
            "automatic_structure_candidates":{"observed_floor_fraction":float((visible&floor).mean()),
            "column_proxy_fraction":float((visible&column).mean()),"wall_proxy_fraction":float((visible&wall).mean())},
            "slots":slots,"line_segments":lines,"slot_neighbors":neighbors,"slot_lane_links":links,"all_paths":paths,
            "observation_counts":{"stationary_episode_seeds":len(parking),"independent_dwell_tracks":len({p["id"] for p in parking}),
                                  "line_pairs":len(pairs),"geometry_only_slot_count":0,
                                  "by_kind":Counter(s["kind"] for s in slots)},
            "ablation":{"A_floor_only":{"slot_candidates":0,"floor_fraction":float(floor.mean())},
                        "B_line_only":{"ungated_parallel_pairs":len(pairs),"supported_candidates":sum(x["kind"]=="LINE_CANDIDATE" for x in slots)},
                        "C_DBSCAN_dwell":len(db),"C_HDBSCAN_dwell":len(hd),"D_direction_supported":sum(s["visual_axis_rad"] is not None for s in slots),
                        "D_size_proxies":sum(s["distinct_tracks"]>0 for s in slots),"E_adjacencies":len(neighbors),"F_slot_lane_links":len(links),
                        "combined":len(slots),"DBSCAN_vs_HDBSCAN":compare(db,hd)},
            **graph}
    save(folder/"graph.json",result)
    return result


def main(a):
    cv.setNumThreads(4)
    a.output.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    result={}
    for tile in VIEWS:
        sequence=list(stream(a.observations/f"{tile}.jsonl"))
        if len(sequence)!=2461:
            raise ValueError(f"Missing source rows: {tile} {len(sequence)}")
        parts={key:one(a,tile,sequence,key) for key in PARTS}
        reference=load(a.r80/"topology"/tile/"graph.json")
        result[tile]={"maps":{k:{x:p[x] for x in ("observation_counts","ablation","unknown_fraction","observed_fraction")}
                    |{"slots":len(p["slots"]),"repeated_edges":len(p["directed_lane_edges"]),
                      "route_nodes":len(p["lane_nodes"]),"slot_lane_links":len(p["slot_lane_links"])}
                    for k,p in parts.items()},
                    "r80_slot_candidates":len(reference["slots"]),
                    "r80_repeated_edges":len(reference["directed_lane_edges"]),
                    "r80_to_r83":compare(reference["slots"],parts["offline"]["slots"]),
                    "time_separated":compare(parts["later_a"]["slots"],parts["later_b"]["slots"]),
                    "initial_vs_later_a":compare(parts["initial"]["slots"],parts["later_a"]["slots"]),
                    "initial_vs_later_b":compare(parts["initial"]["slots"],parts["later_b"]["slots"])}
        print(f"{tile}: {len(parts['offline']['slots'])} slots, {len(parts['offline']['directed_lane_edges'])} observed route edges | total {perf_counter()-start:.1f}s",flush=True)
    save(a.output/"metrics.json",{"views":result,"elapsed_seconds":perf_counter()-start,
                                  "scope":"same camera / image coordinates; no labels opened"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("observations","r78","r79","r80","output"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
