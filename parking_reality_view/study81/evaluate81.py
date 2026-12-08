"""Post-replay audit of historical counts and the archived research-76 boundary."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from evaluate_counts import seconds
from lifecycle import iou
from pipeline import jsonlines,load,save
from reconstruct import TILE_NAMES,panel_quads
from track import VIEWS


def digest(path):
    with path.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()


def metrics(pred,gt):
    delta=np.asarray(pred,float)-gt
    return {"n":len(delta),"mae":float(np.mean(np.abs(delta))),"rmse":float(np.sqrt(np.mean(delta**2))),
            "exact_fraction":float((delta==0).mean()),"mean_signed_error":float(delta.mean())}


def load_frozen(repo):
    base=repo.parent
    archive=load(base/"new_local_support_54_01"/"FROZEN_EVIDENCE.json")
    cache=Path(archive["source_paths"]["detector"])
    if digest(cache)!=archive["inputs"]["detector"]:
        raise RuntimeError("Archived detector hash mismatch")
    cfg=load(Path(archive["source_paths"]["config"]))["rois"]
    actual=defaultdict(dict)
    with gzip.open(cache,"rt",encoding="utf8") as contents:
        for line in contents:
            row=json.loads(line);t=round(row["pts"]*2)
            if abs(row["pts"]-t/2)>.07:continue
            for camera,objects in row["objects"].items():
                actual[camera][t]=[d for d in objects if d["class_id"] in (1,2,3,5,7)]
    state_path=base/"occlusion_ownership_75_01/replay/SHADOW_PREDICTIONS.csv"
    states=defaultdict(dict)
    with state_path.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            if row["operation"]!="BASE8":continue
            t=round(float(row["pts"])*2)
            if abs(float(row["pts"])-t/2)>.07:continue
            states[row["camera"]].setdefault(t,[]).append(row["state_A"] or "UNKNOWN")
    return archive,actual,cfg,states,state_path


def moved(points,matrix,clip):
    if not points:return 0
    pts=cv.perspectiveTransform(np.float32(points).reshape(1,-1,2),matrix)[0]
    return sum(cv.pointPolygonTest(clip,(float(x),float(y)),False)>=0 for x,y in pts)


def comparison(a):
    a.output.mkdir(parents=True,exist_ok=False)
    modern=load(a.monitor)["monitor_grid"]["grid_xy"]
    quads=dict(zip(TILE_NAMES,panel_quads(np.float32(modern)*2)))
    archive,legacy,cfg,states,state_path=load_frozen(a.r76)
    if archive["inputs"]["video"]!="c2efd091392ae0ff0b50164741094a23448ec05f376502da8cb965ec95be0456":
        raise RuntimeError("Archive source differs from historical video")
    with a.labels.open(encoding="utf-8-sig",newline="") as file:
        gt=[(round(seconds(r["timestamp"])*2),r) for r in csv.DictReader(file)]
    raw=defaultdict(dict);wanted={t for t,_ in gt}
    for r in jsonlines(a.detectors/"raw.jsonl"):
        if r["frame"] in wanted:raw[r["tile"]][r["frame"]]=r["detections"]
    movies={};summaries={}
    for i,tile in enumerate(VIEWS,1):
        name=f"cctv{i}"
        rows=load(a.lifecycle/tile/"counts.json")
        old_quad=np.float32(cfg[name]["points"]);quad=quads[tile]
        shared,_=cv.intersectConvexConvex(old_quad,quad)
        w,h=cfg[name]["output_size"]
        from_old=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),old_quad)
        from_new=cv.getPerspectiveTransform(np.float32([[-9.6,-13.5],[489.6,-13.5],[489.6,275.4],[-9.6,275.4]]),quad)
        all_hist=[];limited=[];duplicates=0
        for t,r in gt:
            if not any(x*2<=t<y*2 for x,y in [[650,915],[940,1229]]):continue
            old=legacy[name].get(t,[]);new=raw[tile].get(t,[]);cur=rows["F_RAW"][t]
            p1=[r["center"] for r in old]
            p2=[[(r["box"][0]+r["box"][2])/2,(r["box"][1]+r["box"][3])/2] for r in new]
            all_hist.append({"tick":t,"seconds":t/2,"truth":int(r[f"cctv{i}_count"]),"legacy_raw":len(old),
                             "raw":len(new),"tracker80_observed":rows["A"][t][0],"research80":sum(rows["B80"][t][:2]),
                             "F_conf":rows["F"][t][0],"F_est":rows["F"][t][1],"F_RAW_conf":cur[0],"F_RAW_est":cur[1],
                             "F_unknown":cur[2],"old_raw_in_common_roi":moved(p1,from_old,quad),
                             "modern_raw_in_common_roi":moved(p2,from_new,old_quad)})
            duplicates+=sum(iou(x["box"],y["box"])>.65 for j,x in enumerate(new) for y in new[j+1:])
            state=states[name].get(t,[])
            if state:
                limited.append({"tick":t,"occupied_supported":state.count("OCCUPIED"),
                                "empty_supported":state.count("EMPTY"),
                                "unknown_supported":sum(v not in ("EMPTY","OCCUPIED") for v in state)})
        truth=np.asarray([r["truth"] for r in all_hist])
        scoped={}
        for method,series in rows.items():
            selected=[series[r["tick"]] for r in all_hist]
            scoped[method]={"total_or_operational":metrics([sum(x[:2]) for x in selected],truth)}
            if method in ("F","F_RAW","B80"):
                scoped[method]["confirmed_only"]=metrics([x[0] for x in selected],truth)
        scoped["archived_legacy_raw_separate_roi"]={"total_or_operational":metrics([r["legacy_raw"] for r in all_hist],truth)}
        movies[tile]={"historical":all_hist,"legacy_base8":limited,
                      "legacy_raw":{t:len(v) for t,v in legacy[name].items()},
                      "legacy_state_per_frame":{t:[s.count("OCCUPIED"),s.count("EMPTY"),
                        sum(v not in ("EMPTY","OCCUPIED") for v in s)] for t,s in states[name].items()}}
        anchored=np.asarray([r["tracker80_observed"] for r in all_hist])
        rawcounts=np.asarray([r["raw"] for r in all_hist])
        extra=np.asarray([r["research80"]-r["tracker80_observed"] for r in all_hist])
        summaries[tile]={"counts":scoped,"same_frames":len(all_hist),
                         "roi_overlap":{"intersection_over_old":float(shared/cv.contourArea(old_quad)),
                                        "intersection_over_current":float(shared/cv.contourArea(quad))},
                         "common_roi_raw_mean_difference_modern_minus_legacy":float(np.mean([
                                r["modern_raw_in_common_roi"]-r["old_raw_in_common_roi"] for r in all_hist])),
                         "proxy_detected_box_pairs_iou_gt065":duplicates,
                         "historical_R80_deficit_decomposition":{"truth_minus_raw_mean":float(np.mean(truth-rawcounts)),
                              "raw_minus_cached_tracker_mean":float(np.mean(rawcounts-anchored)),
                              "subtracted_R80_retained_mean":float(extra.mean()),
                              "truth_minus_R80_total_mean":float(np.mean(truth-anchored-extra))},
                         "baseline_sample_zero":{"historical":int(gt[0][1][f"cctv{i}_count"]),
                            "raw":len(raw[tile][0]),"tracked":rows["A"][0][0]},
                         "archived_R76_supported_slot_scope":{"matched_timestamps":len(limited),
                            "max_slots_per_tick":max([0]+[sum(r[k] for k in ("occupied_supported","empty_supported","unknown_supported")) for r in limited]),
                            "example":limited[len(limited)//2] if limited else None},
                         "unidentified":["individual_detector_false_negatives","true_duplicate_entities","true_ID_switches",
                                         "real_exit_and_occlusion_labels","physical_stall_id"]}
    save(a.output/"historical-points.json",movies)
    save(a.output/"metrics.json",{"views":summaries,"source_sha256":archive["inputs"]["video"],
       "archive_raw_sha256":archive["inputs"]["detector"],"archived_state_sha256":digest(state_path),
       "historical_sha256":digest(a.labels),"scope":"same source and historical timestamps; ROI intersection is post-hoc",
       "legacy_compare":"Archived raw detector and BASE8 supported-slot occupancy are distinct from camera-wide vehicle count."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("r76","monitor","labels","detectors","lifecycle","output"):p.add_argument(key,type=Path)
    comparison(p.parse_args())
