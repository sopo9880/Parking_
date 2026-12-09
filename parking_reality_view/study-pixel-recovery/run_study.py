"""Audit original 2/5 FPS paths and reconstruct short causal pixel paths locally."""
import argparse
from collections import Counter, defaultdict, deque
from functools import partial
from itertools import pairwise
from pathlib import Path
from time import perf_counter
import sys

import cv2 as cv
import numpy as np

from archive import Cache, Source, CAMS, clips, digest, read, save
from pixel import Track, border, iou, ranked, step

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"study-motion-association"))
sys.path.insert(0,str(HERE.parent/"study-aisle-count"))
sys.path.insert(0,str(HERE.parent/"study-aisle-integration"))
from association import independently_stationary
from guard import StationaryVeto
from motion import Tracker
from zones import probe


def percentiles(values):
    return [round(float(x),4) for x in np.percentile(values,[25,50,75])] if len(values) else None


def trail_stats(paths,fps):
    gaps=[b[0]-a[0] for path in paths for a,b in pairwise(path)]
    spans=[path[-1][0]-path[0][0] for path in paths]
    return {"tracks":len(paths),"points":sum(map(len,paths)),"span_s_q25_q50_q75":percentiles(spans),
            "gaps_over_native_period":sum(x>1/fps+.01 for x in gaps),
            "unobserved_time_inside_track_s":round(sum(max(0.,x-1/fps) for x in gaps),3),
            "gap_s_q25_q50_q75":percentiles([x for x in gaps if x>1/fps+.01])}


def replay_archived(cache):
    """Replay only local trackers on existing pixels; preserve archived settings."""
    report={}
    for fps in (2,5):
        step_ms=[]
        started=perf_counter()
        trackers={cam:Tracker(fps,partial(probe,np.load(cache.path/f"zones-{cam}.npy")),
                              association_guard=StationaryVeto()) for cam in CAMS}
        for tick,(index,boxes) in cache.rows.items():
            if tick % (10//fps):
                continue
            t0=perf_counter()
            for cam,dets,image in zip(CAMS,boxes,cache.gray[index],strict=True):
                trackers[cam].step(tick/10,dets,image)
            step_ms.append((perf_counter()-t0)*1000)
        for tr in trackers.values():
            tr.finish(1230)
        new={cam:tr.finished for cam,tr in trackers.items()}
        exact=all(len(new[cam])==len(cache.full[fps][cam]) and
                  all(row["id"]==old["id"] and [list(sample) for sample in row["path"]]==old["path"]
                      and row["reason"]==old["reason"]
                      for row,old in zip(new[cam],cache.full[fps][cam],strict=True)) for cam in CAMS)
        if not exact:
            raise ValueError(f"Replayed {fps} FPS tracks diverge from sealed archive")
        report[str(fps)]={**trail_stats([row["path"] for rows in new.values() for row in rows],fps),
                          "sealed_paths_exact":exact,"frames":len(step_ms),
                          "tracks_by_camera":{k:len(v) for k,v in new.items()},
                          "processing_s":round(perf_counter()-started,3),
                          "p95_step_ms":round(float(np.percentile(step_ms,95)),3)}
        print(f"{fps} FPS cached replay reproduced {report[str(fps)]['tracks']} tracks",flush=True)
    return report


def select_cohorts(cache,start,end):
    seeds={fps:defaultdict(list) for fps in (2,5)}
    baselines={}
    for fps,paths in cache.paths.items():
        for key,path in paths.items():
            # At least two published observations available by birth; do not inject a Work identity.
            eligible=[(t,box) for t,box in path[1:] if start<=t<=end]
            if not eligible:
                continue
            when,box=eligible[0]
            if when+1>end:
                continue
            ident=(fps,key)
            baselines[ident]=eligible
            seeds[fps][round(10*when)].append((key,np.array(box[:4])))
    return seeds,baselines


def has_unique_detection(box, detections, threshold):
    viable=sorted([iou(box,other) for other in detections],reverse=True)
    return bool(viable and viable[0]>=threshold and (len(viable)==1 or viable[0]-viable[1]>=.10))


def prefix_duration(times,max_gap):
    for a,b in pairwise(times):
        if b-a>max_gap+.001:
            return a-times[0]
    return times[-1]-times[0] if times else 0.


def trace_observations(track, anchor_times):
    by_pts={t:box for t,box,_ in track.observations}
    return {round(10*t):by_pts[pts] for t,pts in anchor_times.items() if pts in by_pts}


def compare_window(cache, source, window, settings, log):
    start,end,group=window
    seeds,baselines=select_cohorts(cache,start,end)
    active={fps:{cam:{} for cam in CAMS} for fps in (2,5)}
    anchor_times={}
    refs={fps:{c:deque() for c in CAMS} for fps in (2,5)}
    observed=defaultdict(dict)
    for pts,tick,panels in source.sample(start,end,settings["source_stride"],log):
        sec=None if tick is None else tick/10
        if sec is not None:
            anchor_times[sec]=pts
        for fps in (2,5):
            anchor=tick is not None and tick%(10//fps)==0
            feed=anchor and tick//(10//fps)%settings["validation_anchor_period"]!=0
            arrivals=defaultdict(list)
            if anchor:
                for key,box in seeds[fps].get(tick,()):
                    arrivals[key.split(":",1)[0]].append((key,box))
            for j,c in enumerate(CAMS):
                tracks=active[fps][c]
                history=refs[fps][c]
                while history and pts-history[0][0]>4:
                    history.popleft()
                if not any(tr.reason is None for tr in tracks.values()) and not arrivals[c] and not anchor:
                    continue
                dets=np.asarray(cache.rows[tick][1][j],dtype=float).reshape(-1,6)[:,:4] if anchor else None
                if any(tr.reason is None for tr in tracks.values()):
                    viable={}
                    if feed:
                        for k,tr in tracks.items():
                            if tr.reason:
                                continue
                            recent=observed[fps,k]
                            viable[k]={i for i,row in enumerate(dets) if
                                       independently_stationary(row,history,recent,tr.seed_t)}
                    step(tracks,pts,panels[j],dets if feed else None,viable,settings)
                    if feed:
                        for k,tr in tracks.items():
                            if tr.last==pts:
                                observed[fps,k][pts]=tr.box
                for key,box in arrivals[c]:
                    if any(tr.reason is None and iou(tr.box,box)>.60 for tr in tracks.values()):
                        # Retain a paired record for seed conflicts, never force a second ID.
                        tr=Track.open(pts,panels[j],box,dets)
                        tr.reason="duplicate_seed"
                    else:
                        tr=Track.open(pts,panels[j],box,dets)
                    tracks[key]=tr
                    observed[fps,key][pts]=box
                if feed:
                    history.append((pts,dets))
    details=[]
    for (fps,key),baseline in baselines.items():
        cam=key.split(":",1)[0]
        index=CAMS.index(cam)
        track=active[fps][cam][key]
        birth=baseline[0][0]
        deadline=min(end,birth+8.)
        held=[(sec,tick) for sec in anchor_times if birth<sec<=deadline
              and (tick:=round(10*sec))%(10//fps)==0
              and tick//(10//fps)%settings["validation_anchor_period"]==0]
        pixel=trace_observations(track,anchor_times)
        old={round(t*10):np.array(box[:4]) for t,box in baseline}
        probes={"center":0,"pixel":0}
        displacements=[]
        for _,tick in held:
            dets=np.asarray(cache.rows[tick][1][index],dtype=float).reshape(-1,6)[:,:4]
            for mode,obs in (("center",old),("pixel",pixel)):
                if tick in obs and has_unique_detection(np.asarray(obs[tick]),dets,
                                                         settings["minimum_common_anchor_overlap"]):
                    probes[mode]+=1
            if tick in old and tick in pixel:
                displacements.append(round(1-iou(old[tick],np.array(pixel[tick])),4))
        arm={}
        for name,trail in (("center",[(t,box[:4],"DETECTION") for t,box in baseline]),
                           ("pixel",track.observations)):
            clock=[t for t,_,_ in trail]
            history=deque()
            seen={}
            suspect=0
            nominal=(1/fps) if name=="center" else .075
            previous=None
            for sec,coords,_ in trail:
                if name=="pixel":
                    t=next((tick for tick,box in pixel.items()
                            if tick in cache.rows and anchor_times.get(tick/10)==sec),None)
                else:
                    t=round(10*sec)
                if t is None or t%(10//fps):
                    continue
                while history and t/10-history[0][0]>4:
                    history.popleft()
                box=np.array(coords)
                if previous is not None and iou(previous,box)<.44 and independently_stationary(box,history,seen):
                    suspect+=1
                seen[t/10]=box
                curr=np.asarray(cache.rows[t][1][index],dtype=float).reshape(-1,6)[:,:4]
                history.append((t/10,curr))
                previous=box
            gaps=[b-a for a,b in pairwise(clock) if b-a>nominal+.025]
            arm[name]={"seconds":round(clock[-1]-clock[0],4),
                       "continuous_s":round(prefix_duration(clock,settings["bridge_gap_s"]),4),
                       "internal_gap_count":len(gaps),"internal_gap_s":round(sum(gaps),4),
                       "points":len(clock),"suspected_stationary_jumps":suspect,
                       "border_observations":sum(border(np.array(box),(486,864)) for _,box,_ in trail)}
        details.append({"track":key,"camera":cam,"group":group,"fps":fps,"birth":birth,
                        "center":arm["center"],"pixel":arm["pixel"],"probe_slots":len(held),
                        "probe_matches":probes,"pixel_end":track.reason or "window_end",
                        "flags":dict(track.flags),"heldout_center_disagreement":displacements,
                        "path":track.observations})
    return details


def summarize(details):
    report={}
    for fps in (2,5):
        report[str(fps)]={}
        for group in ("all","work","control"):
            rows=[d for d in details if d["fps"]==fps and (group=="all" or d["group"]==group)]
            flags=Counter()
            for row in rows:
                flags.update(row["flags"])
            part={"paired_seeds":len(rows),"held_out_anchor_slots":sum(d["probe_slots"] for d in rows),
                  "pixel_flags":dict(flags),"pixel_segment_end":dict(Counter(d["pixel_end"] for d in rows)),
                  "same_anchor_box_one_minus_iou":percentiles([value for d in rows for value in
                                                               d["heldout_center_disagreement"]])}
            for method in ("center","pixel"):
                part[method]={"total_tracklet_s":round(sum(d[method]["seconds"] for d in rows),3),
                    "span_s_q25_q50_q75":percentiles([d[method]["seconds"] for d in rows]),
                    "continuous_span_s_q25_q50_q75":percentiles([d[method]["continuous_s"] for d in rows]),
                    "internal_gap_count":sum(d[method]["internal_gap_count"] for d in rows),
                    "internal_gap_s":round(sum(d[method]["internal_gap_s"] for d in rows),3),
                    "observations":sum(d[method]["points"] for d in rows),
                    "heldout_detection_overlap":sum(d["probe_matches"][method] for d in rows),
                    "suspected_stationary_jumps":sum(d[method]["suspected_stationary_jumps"] for d in rows),
                    "border_observations":sum(d[method]["border_observations"] for d in rows)}
            report[str(fps)][group]=part
    return report


def field(root,video,monitor,out):
    cfg=read(HERE/"protocol.json")
    started=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(2)
    cache=Cache(root)
    source=Source(video,monitor,cache)
    baseline=replay_archived(cache)
    windows=clips(root,cfg)
    details=[]
    for i,window in enumerate(windows,1):
        details.extend(compare_window(cache,source,window,cfg,out/f"decode-{i}.log"))
        print(f"{i}/{len(windows)} source clips, {source.source_frames} native frames, {perf_counter()-started:.1f}s",
              flush=True)
    ledger=out/"paths-local.json"
    save(ledger,details)
    summary={"cache":{"capture":cache.config,"files_sha256":cache.provenance,
                      "union_ticks":len(cache.rows),"overlapping_fps_ticks":sum(t%10==0 for t in cache.rows)},
             "archived_replayed":baseline,"all_173_frozen":trail_stats(list(cache.frozen.values()),2),
             "source":{"resolution":[source.width,source.height],"webcam_fps":source.native_fps,
                       "consumed_frames":source.source_frames,"verified_panel_anchors":source.overlap_frames,
                       "maximum_cached_gray_mae":source.maximum_gray_mae,"work_windows_before_merging":5,
                       "processed_work_windows":sum(w[2]=="work" for w in windows),
                       "processed_control_windows":sum(w[2]=="control" for w in windows),
                       "source_seconds":sum(b-a for a,b,_ in windows)},
             "matched_window_experiment":summarize(details),"identity_truth_field":None,
             "evidence_sha256":digest(ledger),"protocol_sha256":digest(HERE/"protocol.json"),
             "opencv":cv.__version__,"wall_s":round(perf_counter()-started,3)}
    save(out/"field.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","video","monitor","out"):
        parser.add_argument(name,type=Path)
    field(**vars(parser.parse_args()))
