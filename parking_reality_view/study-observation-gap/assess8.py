"""Summarize sealed paired observations and preserve identity uncertainty."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np

from cases import cases, times, CAMS
from pixels import roi, ordered_rect
from source import Source, digest, read


def dominant(a,b,area,luma_delta,chroma_delta=None):
    d=b.astype(np.int16)-a.astype(np.int16)
    if d.ndim==2:
        changed=np.abs(d-np.median(d))>=luma_delta
    else:
        shifted=d-np.median(d,axis=(0,1))
        changed=(np.abs(shifted[:,:,0])>=luma_delta)|(np.abs(shifted[:,:,1:])>=chroma_delta).any(axis=2)
    count,_,stats,centers=cv.connectedComponentsWithStats(changed.astype(np.uint8))
    order=np.argsort(-stats[1:,cv.CC_STAT_AREA])+1
    if not order.size:
        return None
    strongest=order[0]
    pixels=stats[strongest,cv.CC_STAT_AREA]
    if pixels<area or (len(order)>1 and stats[order[1],cv.CC_STAT_AREA]>=.5*pixels):
        return None
    return centers[strongest],float(pixels)


def direction(deck,area,threshold,color=None,scale=(1,1)):
    first=dominant(deck[0],deck[1],area,threshold,color)
    last=dominant(deck[2],deck[3],area,threshold,color)
    if not first or not last or not .5<=last[1]/first[1]<=2:
        return None
    move=(last[0]-first[0])*np.array(scale)
    length=np.linalg.norm(move)
    return move/length if length>=4 else None


def direction_comparison(panels,keys,source,cam,before,after,rect,cfg,move):
    pair=(before[0],before[-1],after[0],after[-1])
    index=CAMS.index(cam)
    x,y,r,b=rect
    low_x,low_y,low_r,low_b=ordered_rect(np.array(rect)*[.25,122/486,.25,122/486],216,122)
    native=[cv.cvtColor(panels[keys[t],index,y:b,x:r],cv.COLOR_BGR2LAB) for t in pair]
    gray=[source.gray[source.index[t],index,low_y:low_b,low_x:low_r] for t in pair]
    a=direction(gray,2,cfg["background_luma_min_delta"],scale=(4,486/122))
    b=direction(native,cfg["coherent_native_min_pixels"],cfg["background_luma_min_delta"],cfg["chroma_min_delta"])
    reference=np.asarray(move["last_direction_xy"])
    length=np.linalg.norm(reference)
    agreement=bool(b@a>=.7) if b is not None and a is not None else None
    directional_match_to_box=(bool(b@(reference/length)>=.7) if b is not None and length>=4 else None)
    return {"cached_component_motion":a is not None,"native_component_motion":b is not None,
            "both_direction_compatible":agreement,"native_compatible_with_frozen_box_direction":directional_match_to_box}


def overlaps_at_each_tick(source,camera,ticks,region):
    x,y,r,b=region
    area=max(1,(r-x)*(b-y))
    answer=[]
    for t in ticks:
        near=0
        for box in source.observations(camera,t):
            bx,by,br,bb=box[:4]
            intersect=max(0,min(r,br)-max(x,bx))*max(0,min(b,bb)-max(y,by))
            if intersect/area>=.15:
                near+=1
        answer.append(near)
    return answer


def analyze(out,root,prior,public):
    file=out/"audit-local.json"
    seal=read(out/"seal.json")
    if digest(file)!=seal["sha256"]:
        raise ValueError("Paired observation audit failed seal")
    data=read(file)
    reference=prior/"inference-local.json"
    if digest(reference)!=data["stage7"] or digest(reference)!=read(prior/"seal.json")["sha256"]:
        raise ValueError("Wrong sealed event window source")
    study=cases(read(reference),root)
    cfg=data["protocol"]
    source=Source(root)
    if source.fingerprint!=data["input"]:
        raise ValueError("Cached pixels changed after auditing")
    panels=np.load(data.get("local_panels") or out/"panels-local.npy",mmap_mode="r")
    ticks=set()
    for row in data["records"]:
        for measurement in row["comparisons"]:
            t=measurement["tick"]
            if "before" in measurement:
                for key in ("before","after","shift_before","shift_after"):
                    ticks.update(measurement[key])
                continue
            for offset in (0,cfg["context_shift_s"]):
                ticks.update(times(t+offset,cfg["before_offsets_s"]+cfg["after_offsets_s"]))
    keys={t:i for i,t in enumerate(sorted(ticks))}
    if data.get("verified_indices") is not None:
        keys={float(k):v for k,v in data["verified_indices"].items()}
    elif len(keys)!=len(panels):
        raise ValueError("Rectified frame registry differs")
    comparisons=[]
    patients=[]
    minimum=cfg["coherent_region_min_fraction"]
    for row,planned in zip(data["records"],study,strict=True):
        flags=set()
        phases=[]
        for test,(_,_,move) in zip(row["comparisons"],planned["anchors"],strict=True):
            target=test["target_camera"]
            active={k:v["current"] for k,v in test["camera_inputs"].items() if v["current"] is not None}
            item=active.get(target)
            aligned_time={k for k,v in active.items() if k!=target and v["color_and_luma_change_fraction"]>=minimum}
            shifted_time={k for k,v in test["camera_inputs"].items() if k!=target and
                          v["shifted"] and v["shifted"]["color_and_luma_change_fraction"]>=minimum}
            value={"phase":test["phase"],"target_camera":target,"other_view_signal_count":len(aligned_time),
                   "time_shift_view_signal_count":len(shifted_time)}
            if item and item["native_change_global_percent"]<cfg["duplicate_global_shift_flag_percent"]:
                value.update(item)
                t=test["tick"]
                rectangle,footprint=roi(move,test["phase"]=="last_observed",cfg["expanded_roi_box_padding"])
                before=test.get("before",times(t,cfg["before_offsets_s"]))
                after=test.get("after",times(t,cfg["after_offsets_s"]))
                occupancy=overlaps_at_each_tick(source,target,before+after,footprint)
                value["A_frames_with_footprint_box"]=sum(x>0 for x in occupancy)
                value["A_competing_boxes_in_footprint"]=any(x>=2 for x in occupancy)
                value["sample_before_after_span_s"]=round(after[-1]-before[0],3)
                value.update(direction_comparison(panels,keys,source,target,
                             test.get("before",times(t,cfg["before_offsets_s"])),
                             test.get("after",times(t,cfg["after_offsets_s"])),rectangle,cfg,move))
                value["native_only_persistent"]=item["native_luma_only_fraction"]>=minimum or item["native_chroma_only_fraction"]>=minimum
                value["cached_persistent"]=item["cached_luma_fraction"]>=minimum
                if value["cached_persistent"]:
                    flags.add("CACHE_HAS_PIXEL_EVIDENCE")
                if value["native_only_persistent"]:
                    flags.add("NATIVE_ADDITIONAL_PIXEL_EVIDENCE")
                if item["stable_footprint_change_fraction"]>=minimum:
                    flags.add("PERSISTENT_FOOTPRINT_CHANGE_UNVERIFIED_SURFACE")
                if not value["native_only_persistent"] and not value["cached_persistent"]:
                    flags.add("NO_LOCAL_PERSISTENT_CUE")
                comparisons.append({"group":row["group"],**value})
            elif item:
                flags.add("GLOBAL_CHANGE_CONFOUND")
            elif target is None:
                value["screen_level_context_only"]={cam:{key:r[key] for key in
                    ("cached_luma_fraction","native_luma_only_fraction","native_chroma_only_fraction")}
                    for cam,r in active.items()}
                flags.add("DIRECTION_GAP_NO_ANCHORED_VEHICLE")
            else:
                flags.add("PAIRED_FRAMES_UNAVAILABLE")
            phases.append(value)
        patients.append({"case":row["case"],"group":row["group"],"flags":sorted(flags),
                         "physical_identity":"UNVERIFIED","phases":phases})
    categories=defaultdict(list)
    for row in comparisons:
        categories[row["group"]].append(row)
    aggregate={}
    for name,rows in categories.items():
        aggregate[name]={"anchors":len(rows),**{key:sum(bool(r.get(key)) for r in rows)
          for key in ("native_only_persistent","cached_persistent","cached_component_motion","native_component_motion",
                      "both_direction_compatible","native_compatible_with_frozen_box_direction","A_competing_boxes_in_footprint")},
          "median_pair_span_s":median(r["sample_before_after_span_s"] for r in rows),
          "native_component_without_cache":sum(r["native_component_motion"] and not r["cached_component_motion"] for r in rows),
          "persistent_footprint_change":sum(r["stable_footprint_change_fraction"]>=minimum for r in rows),
          "unboxed_context_change":sum(r["new_pixel_outside_box_fraction"]>=minimum for r in rows),
          "median_native_chroma_only_fraction":round(median(r["native_chroma_only_fraction"] for r in rows),5),
          "paired_multi_view_activity":sum(r["other_view_signal_count"]>0 for r in rows),
          "time_shift_multi_view_activity":sum(r["time_shift_view_signal_count"]>0 for r in rows)}
    result={"media":data["media"],"elapsed_decode_and_compare_s":seal["elapsed_s"],
            "case_counts":dict(Counter(r["group"] for r in patients)),"comparison":aggregate,
            "case_detail":patients,"new_vehicle_detection_verified":None,"body_parts_or_occluder_labels_verified":None,
            "new_cross_view_identity_verified":None,"physical_departure_verified":None}
    public.mkdir(parents=True,exist_ok=True)
    (public/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    label={"early_open":"Early open","full_unresolved":"Full unresolved",
           "other_followup":"Other follow-up","balanced_control":"Paired controls"}
    cats=list(aggregate)
    vals=np.arange(len(cats))
    f,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
    for off,key,name,color in ((-.22,"cached_persistent","Cached luma","#527a94"),
                               (0,"native_only_persistent","Extra native pixels","#ac6945"),
                               (.22,"persistent_footprint_change","Vacated footprint change","#587b60")):
        ax.bar(vals+off,[100*aggregate[k][key]/aggregate[k]["anchors"] for k in cats],
               width=.2,color=color,label=name)
    ax.set(xticks=vals,xticklabels=[label[k] for k in cats],ylabel="Evaluated anchors (%)",
           title="Persistent pixel cues in matched-time windows")
    ax.spines[["top","right"]].set_visible(False)
    ax.set_ylim(0,100)
    ax.legend(frameon=False)
    f.savefig(public/"comparison.png",dpi=150)
    plt.close(f)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("out","root","prior","public"):
        parser.add_argument(name,type=Path)
    analyze(**vars(parser.parse_args()))
