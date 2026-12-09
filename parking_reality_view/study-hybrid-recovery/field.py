"""Run one masked-input comparison in the same native source windows."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from hybrid import Engine, MODES, HERE, iou
from archive import CAMS, Cache, Source, clips, digest, read, save
from run_study import select_cohorts, has_unique_detection, prefix_duration, percentiles

PIXEL_SETTINGS=read(HERE/"study-pixel-recovery"/"protocol.json")
CFG=read(Path(__file__).with_name("protocol.json"))


def measure(trace, sample_pts, seed_s, end, fps, camera, cache):
    seen={t:(box,state) for t,box,state in trace.log}
    held=[(tick,pts) for tick,pts in sample_pts.items() if seed_s<tick/10<=min(seed_s+8,end)
          and tick%(10//fps)==0 and (tick//(10//fps))%CFG["field_holdout_period"]==0]
    confirmations,marginal,missing=0,0,0
    for tick,pts in held:
        box,state=seen.get(pts,(None,"UNKNOWN"))
        detections=np.asarray(cache.rows[tick][1][camera],dtype=float).reshape(-1,6)[:,:4]
        if box is None:
            missing+=1
        elif has_unique_detection(np.asarray(box),detections,.50):
            confirmations+=1
        else:
            marginal+=1
    states=Counter(s for _,_,s in trace.log)
    observed=[t for t,box,_ in trace.log if box is not None]
    scheduled=[(tick,pts) for tick,pts in sample_pts.items() if seed_s<tick/10<=min(seed_s+8,end)
               and tick%(10//fps)==0]
    unknown=[seen.get(pts,(None,"UNKNOWN"))[0] is None for _,pts in scheduled]
    gaps=sum(l and (i==0 or not unknown[i-1]) for i,l in enumerate(unknown))
    return {"heldout_slots":len(held),"heldout_overlap":confirmations,
            "heldout_observed_without_unique_overlap":marginal,"heldout_unknown":missing,
            "span_s":observed[-1]-observed[0] if observed else 0.,
            "continuous_span_s":prefix_duration(observed,.5),
            "anchor_unknown":sum(unknown),"anchor_slots":len(unknown),"anchor_unknown_runs":gaps,
            "detector_points":states["DETECTION"],"pixel_points":states["PIXEL_OBSERVED"],
            "unknown_emissions":states["UNKNOWN"],"diagnostic":dict(trace.diagnostics),
            "terminal_state":trace.closing or "window_end"}


def field_window(cache,source,window,log):
    start,end,group=window
    seeds,source_paths=select_cohorts(cache,start,end)
    modes={mode:{fps:{cam:Engine(mode,fps,CFG,PIXEL_SETTINGS) for cam in CAMS} for fps in (2,5)}
           for mode in MODES}
    pts_map={}
    for pts,tick,panels in source.sample(start,end,PIXEL_SETTINGS["source_stride"],log):
        if tick is not None:
            pts_map[tick]=pts
        for fps in (2,5):
            clock=tick is not None and tick%(10//fps)==0
            feed=clock and (tick//(10//fps))%CFG["field_holdout_period"]!=0
            now=defaultdict(list)
            if clock:
                for key,box in seeds[fps].get(tick,()):
                    now[key.split(":",1)[0]].append((key,box))
            for j,cam in enumerate(CAMS):
                arrivals=now[cam]
                observations=None
                if feed:
                    observations=cache.rows[tick][1][j]
                elif arrivals:
                    # A held-out tick may bootstrap a new comparison but cannot refresh
                    # existing tracks or leak the other detections.
                    observations=[]
                    for _,box in arrivals:
                        near=[row for row in cache.rows[tick][1][j] if iou(box,np.asarray(row[:4]))>=.99]
                        if len(near)!=1:
                            raise ValueError("Missing unique seed detection")
                        observations.append(near[0])
                for mode in MODES:
                    modes[mode][fps][cam].update(pts,panels[j],observations,arrivals,seed_only=clock and not feed)
    output=[]
    details=[]
    for (fps,key),path in source_paths.items():
        cam=key.split(":",1)[0]
        for mode in MODES:
            tr=modes[mode][fps][cam].tracks[key]
            values=measure(tr,pts_map,path[0][0],end,fps,CAMS.index(cam),cache)
            output.append({"fps":fps,"group":group,"mode":mode,**values})
            details.append({"track":key,"mode":mode,"fps":fps,"group":group,"path":tr.log})
    return output,details


def aggregate(rows):
    keys=("heldout_slots","heldout_overlap","heldout_observed_without_unique_overlap","heldout_unknown",
          "anchor_unknown","anchor_slots","anchor_unknown_runs","detector_points","pixel_points","unknown_emissions")
    combined={}
    for fps in (2,5):
        groups={}
        for group in ("all","work","control"):
            arms={}
            for mode in MODES:
                selected=[r for r in rows if r["fps"]==fps and r["mode"]==mode and
                          (group=="all" or r["group"]==group)]
                diag=Counter()
                for r in selected:
                    diag.update(r["diagnostic"])
                arms[mode]={"tracks":len(selected),**{k:sum(r[k] for r in selected) for k in keys},
                            "span_s_q25_q50_q75":percentiles([r["span_s"] for r in selected]),
                            "continuous_s_q25_q50_q75":percentiles([r["continuous_span_s"] for r in selected]),
                            "diagnostic":dict(diag),"end":dict(Counter(r["terminal_state"] for r in selected))}
            if len({(r["tracks"],r["heldout_slots"],r["anchor_slots"]) for r in arms.values()})!=1:
                raise ValueError("The four trial arms do not share evaluation exposures")
            groups[group]=arms
        combined[str(fps)]=groups
    return combined


def run(root,video,monitor,out):
    cv.setNumThreads(2)
    started=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    cache=Cache(root)
    source=Source(video,monitor,cache)
    windows=clips(root,PIXEL_SETTINGS)
    all_rows,all_details=[],[]
    for i,window in enumerate(windows,1):
        rows,details=field_window(cache,source,window,out/f"decode-{i}.log")
        all_rows.extend(rows)
        all_details.extend(details)
        print(f"{i}/{len(windows)} clips, {source.source_frames} frames, {perf_counter()-started:.1f}s",
              flush=True)
    paths=out/"tracks-local.json"
    save(paths,all_details)
    saved=read(root/"pixel-recovery-verified"/"field.json")
    if (source.source_frames!=saved["source"]["consumed_frames"] or
        source.overlap_frames!=saved["source"]["verified_panel_anchors"]):
        raise ValueError("Source frame coverage changed from archived pixel comparison")
    save(out/"field.json",{"windows":len(windows),"seconds":sum(b-a for a,b,_ in windows),
                           "source_frames":source.source_frames,"gray_check_panel_frames":source.overlap_frames,
                           "maximum_gray_mae":source.maximum_gray_mae,"all_modes":aggregate(all_rows),
                           "cache_sha256":cache.provenance["detections.jsonl"],"output_seal":digest(paths),
                           "protocol_sha256":digest(Path(__file__).with_name("protocol.json")),
                           "wall_s":round(perf_counter()-started,3),"field_identity_accuracy":None})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","video","monitor","out"):
        cli.add_argument(k,type=Path)
    run(**vars(cli.parse_args()))
