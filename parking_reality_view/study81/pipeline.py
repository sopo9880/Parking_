"""Join the historical same-input stream with current detector and functional evidence."""
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import json
from time import perf_counter

import numpy as np
import psutil

from lifecycle import Lifecycle, RULE, iou
from track import VIEWS
from functional import replay as replay80

N=2461
METHODS=("A","B80","C2","C5","C8","C15","D","E","F","F_RAW")


def load(path):
    return json.loads(path.read_bytes())


def save(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False),encoding="utf8")


def jsonlines(path):
    with path.open(encoding="utf8") as h:
        for line in h:
            yield json.loads(line)


def partition(path,name):
    rows={t:[[] for _ in range(N)] for t in VIEWS}
    for packet in jsonlines(path):
        if name=="tracked":
            rows[packet["tile"]][packet["frame"]].append(packet)
        else:
            rows[packet["tile"]][packet["frame"]]=packet
    return rows


def develop_context(r78,r80,tile,old):
    g=load(r80/"topology"/tile/"graph.json")
    # Nearby dwell proxies can claim the same observed housing. Consolidate only
    # overlapping boxes, then regenerate node indices and adjacency references.
    slots=[];refs={}
    for d in sorted(g["slots"],key=lambda r:-r["dev_dwell_observations"]):
        matches=[n for n in slots if iou(d["vehicle_bbox_proxy"],n["vehicle_bbox_proxy"])>=.56
                 and np.linalg.norm(np.asarray(d["center"])-n["center"])<=32]
        if not matches:
            identifier=len(slots)
            slots.append({**d,"id":identifier,"merged_proxy_ids":[d["id"]]})
        else:
            s=matches[0];s["merged_proxy_ids"].append(d["id"]);identifier=s["id"]
        refs[d["id"]]=identifier
    g["slots"]=slots
    g["slot_neighbors"]=sorted(set(tuple(sorted([refs[a],refs[b]])) for a,b in g["slot_neighbors"] if refs[a]!=refs[b]))
    g["slot_lane_links"]=sorted(set((refs[a],b) for a,b in g["slot_lane_links"]))
    masks=[]
    for stage in ("dev1","dev2"):
        with np.load(r78/"analysis"/"dev"/stage/tile/"reconstruction.npz",allow_pickle=False) as npz:
            lab=npz["labels"];mask=(lab==2)|(lab==3)
            masks.append(mask)
    structure=np.logical_and.reduce(masks)
    witnessed=np.zeros_like(structure)
    for begin,end in RULE["dev"]:
        for frame in old[round(begin*2):round(end*2)]:
            for r in frame:
                x1,y1,x2,y2=np.rint(r["box"]).astype(int)
                witnessed[max(y1,0):min(y2,270),max(x1,0):min(x2,480)]=True
    g["static_occlusion_proxy_fraction"]=float(structure.mean())
    g["dev_vehicle_witnessed_fraction"]=float(witnessed.mean())
    return g,structure,witnessed


def aligned(old,raw):
    rows=[];used=set()
    for r in old:
        options=[(iou(r["box"],det["box"]),i) for i,det in enumerate(raw) if i not in used
                 and det["class"]==r["class"]]
        best,j=max(options,default=(0,-1))
        if best>=.53:
            used.add(j)
            rows.append({**r,**{name:raw[j][name] for name in ("appearance","polygon")},
                         "detector_matching_iou":round(best,4)})
        else:rows.append(r)
    return rows,[(i,d) for i,d in enumerate(raw) if i not in used]


def retain_raw(unmatched,base,previous,serial):
    selected=[];assigned=set()
    confidence=RULE["policy"]["F"]["initial_raw_seed_confidence"]
    for _,row in sorted(unmatched,key=lambda r:-r[1]["confidence"]):
        if row["confidence"]<confidence or row["class"] not in (2,5,7):continue
        if max((iou(d["box"],row["box"]) for d in base+selected),default=0)>.36:continue
        scores=[(iou(d["box"],row["box"]),i) for i,d in enumerate(previous)
                if i not in assigned and d["class"]==row["class"]]
        best,i=max(scores,default=(0,-1))
        if best>=.45:
            label=previous[i]["id"];assigned.add(i)
        else:
            label=f"raw-{serial}";serial+=1
        selected.append({**row,"id":label,"observation_origin":"RAW_UNASSOCIATED"})
    return selected,serial


def policies(name,graph,structure):
    k=int(name[1:]) if name.startswith("C") else name
    return Lifecycle(k,graph,structure)


def counts(output):
    return [len(output["observed"]),len(output["estimated"]),len(output["unknown"]),len(output["exit_candidates"])]


def run(args):
    start=perf_counter()
    args.output.mkdir(parents=True,exist_ok=False)
    proc=psutil.Process()
    archived=partition(args.r79/"tracks/observations.jsonl","tracked")
    direct=partition(args.detector/"raw.jsonl","raw")
    results={}
    for tile in VIEWS:
        started=perf_counter()
        path=args.output/tile;path.mkdir()
        old=archived[tile];raw=direct[tile]
        if any(not x for x in raw):raise ValueError("Incomplete raw video observations")
        graph,structure,area=develop_context(args.r78,args.r80,tile,old)
        save(path/"graph.json",graph)
        np.savez_compressed(path/"structure.npz",structure=structure,dev_vehicle_witnessed=area)
        b80_graph=load(args.r80/"topology"/tile/"graph.json")
        b80=replay80(old,b80_graph)
        baseline_exact = load(args.r80/"topology"/tile/"replay.json")
        assert [[len(x),sum(r["provenance"]!="observed" for r in x)] for x in b80] == [
                [len(x),sum(r["provenance"]!="observed" for r in x)] for x in baseline_exact]
        engines={name:policies(name,graph,structure) for name in METHODS[2:]}
        series={n:[] for n in METHODS};series["RAW25"]=[]
        unmatched=[]; hist_matches=[];baseline_counts=[];maskless=0
        last=[];serial=1
        delays=[]
        start_rss=proc.memory_info().rss;max_rss=start_rss
        with (path/"stream.jsonl").open("w",encoding="utf8") as handle,             (path/"enhanced-input.jsonl").open("w",encoding="utf8") as enhanced:
            for t in range(N):
                pkt=raw[t]
                rs,extras=aligned(old[t],pkt["detections"])
                supplement,serial=retain_raw(extras,rs,last,serial)
                last=supplement
                unmatched.append(len(extras))
                hist_matches.append(sum("appearance" in r for r in rs))
                baseline_counts.append(len(rs))
                maskless+=sum(r.get("contact") is None for r in rs)
                enhanced.write(json.dumps({"rows":rs,"glare":pkt["glare"]},separators=(",",":"))+"\n")
                series["A"].append([len(rs),0,0,0])
                series["RAW25"].append([len(pkt["detections"]),0,0,0])
                b80_est=sum(r["provenance"]!="observed" for r in b80[t])
                series["B80"].append([len(b80[t])-b80_est,b80_est,0,0])
                view={}
                for name,engine in engines.items():
                    stage=perf_counter()
                    o=engine.step(t,rs+supplement if name=="F_RAW" else rs,pkt["glare"])
                    if name=="F":delays.append((perf_counter()-stage)*1000)
                    series[name].append(counts(o))
                    if name in ("F","F_RAW"):view[name]=o
                handle.write(json.dumps({"frame":t,**view},separators=(",",":"),allow_nan=False)+"\n")
                if t%200==0:max_rss=max(max_rss,proc.memory_info().rss)
        for name in ("F","F_RAW","E"):
            with (path/f"transitions-{name}.jsonl").open("w",encoding="utf8") as h:
                for row in engines[name].events:h.write(json.dumps(row,separators=(",",":"))+"\n")
        save(path/"counts.json",series)
        results[tile]={"same_stream_B80_exact":True,"frames":N,
                       "fresh_detector_unassigned_count":sum(unmatched),
                       "observed_B80":sum(baseline_counts),"aligned_fresh_count":sum(hist_matches),
                       "tracked_without_mask_contact":maskless,
                       "glare_frames_positive_pixels":sum(max(p["glare"])>18 for p in raw),
                       "old_dwell_nodes":len(b80_graph["slots"]),"merged_dwell_nodes":len(graph["slots"]),
                       "static_occlusion_proxy_fraction":graph["static_occlusion_proxy_fraction"],
                       "F_latency_ms_p50_p95_p99":np.quantile(delays,[.5,.95,.99]).tolist(),
                       "F_single_policy_approx_hz":1000/np.mean(delays),
                       "sampled_cpu_process_peak_MiB":max_rss/2**20,
                       "F_transitions":dict(Counter(e["to"] for e in engines["F"].events)),
                       "F_RAW_added_observed":sum(x[0]-y[0] for x,y in zip(series["F_RAW"],series["F"])),
                       "elapsed_seconds":perf_counter()-started}
        print(f"{tile}: {results[tile]['elapsed_seconds']:.1f}s | detector/tracker count streams",flush=True)
    save(args.output/"metrics.json",{"views":results,"elapsed_seconds":perf_counter()-start,
                                     "cases_lock":RULE["success"],"physical_geometry":"FROZEN"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("r78","r79","r80","detector","output"):p.add_argument(key,type=Path)
    run(p.parse_args())
