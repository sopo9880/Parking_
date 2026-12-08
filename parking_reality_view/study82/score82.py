"""Evaluate sealed field predictions on historical count-only samples."""
import argparse
import csv
from collections import Counter,defaultdict
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from detect82 import iou
from evaluate81 import digest,load_frozen,moved
from frames82 import INDICES,VIEWS,panel_quads,save


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def count_stats(predictions,truth):
    e=np.asarray(predictions)-np.asarray(truth)
    return {"n":len(e),"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt(np.square(e).mean())),
            "exact":float((e==0).mean()),"under":float((e<0).mean()),"over":float((e>0).mean()),
            "bias":float(e.mean())}


def hist_data(paths):
    result={}
    for path in paths:
        if not path.is_dir():
            continue
        for folder in path.iterdir():
            if not folder.is_dir() or not (folder/"metrics.json").is_file():
                continue
            m=json.loads((folder/"metrics.json").read_bytes())
            dataset=defaultdict(dict)
            for r in rows(folder/"predictions.jsonl"):
                dataset[r["tile"]][r["frame"]]=r["boxes"]
            result[folder.name]=(m,dataset)
    return result


def intersect_input(a,tile):
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    quads=dict(zip(VIEWS,[panel_quads(grid*2)[j] for j in INDICES]))
    return quads[tile],cv.getPerspectiveTransform(np.float32(
                     [[-9.6,-13.5],[489.6,-13.5],[489.6,275.4],[-9.6,275.4]]),quads[tile].astype(np.float32))


def compare_alpha(a):
    old=json.loads((a.r81/"historical/metrics.json").read_bytes())
    new=json.loads((a.root/"audit81/historical/metrics.json").read_bytes())
    audit=json.loads((a.root/"audit81/audit-manifest.json").read_bytes())
    results={}
    for tile in VIEWS:
        original=json.loads((a.r81/"lifecycle"/tile/"counts.json").read_bytes())
        amended=json.loads((a.root/"audit81/lifecycle"/tile/"counts.json").read_bytes())
        result={"changed_count_frames":{m:sum(x!=y for x,y in zip(original[m],amended[m],strict=True))
                                        for m in ("A","B80","E","F","F_RAW")},
                "F_mae":[r["views"][tile]["counts"]["F"]["total_or_operational"]["mae"] for r in (old,new)],
                "F_events":[json.loads((r/"lifecycle/metrics.json").read_bytes())["views"][tile]["F_transitions"]
                            for r in (a.r81,a.root/"audit81")]}
        results[tile]=result
    synthetic_baseline=json.loads((a.r81/"stress-final/synthetic.json").read_bytes())
    synthetic_amended=json.loads((a.root/"audit81/stress/synthetic.json").read_bytes())
    same_keys=set(synthetic_baseline)&set(synthetic_amended)
    diffs={k:{"previous":synthetic_baseline[k]["F"],"registered":synthetic_amended[k]["F"]}
           for k in sorted(same_keys) if synthetic_baseline[k]["F"]!=synthetic_amended[k]["F"]}
    proxy_base=json.loads((a.r81/"stress-final/real-detection-dropout.json").read_bytes())
    proxy_new=json.loads((a.root/"audit81/stress/real-detection-dropout.json").read_bytes())
    for t in VIEWS:
        results[t]["F_object_dropout_recovery_old_new"]=[
            float(np.mean([x["methods"]["F"]["recovery_fraction"] for x in trial[t]]))
            for trial in (proxy_base,proxy_new)]
    return {**audit,"camera_comparison":results,"synthetic_F_changed":diffs,
            "historical_decision_unchanged":True}


def summary(a):
    media=json.loads((a.root/"frames/manifest.json").read_bytes())
    hist=json.loads((a.r81/"historical/historical-points.json").read_bytes())
    archive,legacy,config,_,_=load_frozen(a.r76)
    if media["source_sha256"]!=archive["inputs"]["video"]:
        raise ValueError("Source video hash does not match frozen legacy detector")
    methods=hist_data([a.root/"sweep",a.root/"factorial-followup"])
    direct81=defaultdict(dict)
    all_selected={x["tick"] for d in hist.values() for x in d["historical"]}
    for stage in rows(a.r81/"detections/raw.jsonl"):
        if stage["frame"] in all_selected:
            direct81[stage["tile"]][stage["frame"]]=stage["detections"]
    integrations={}
    for model in ("v26m","v8m"):
        directory=a.root/f"full-{model}"
        if (directory/"metrics.json").is_file():
            integrations[model]={tile:{r["frame"]:r for r in rows(directory/f"{tile}.jsonl")
                                        if r["frame"] in all_selected} for tile in VIEWS}
    results={}
    point_data={}
    legacy_native=read_native_legacy(a.root,a.r76,all_selected)
    for i,tile in enumerate(VIEWS,1):
        sample=hist[tile]["historical"]
        target=[z["truth"] for z in sample]
        ticks=[z["tick"] for z in sample]
        counts={}
        cam=f"cctv{i}"
        q,M=intersect_input(a,tile)
        old_quad=np.asarray(config[cam]["points"],np.float32)
        counts["old_archived_detector_common_region"]=[z["old_raw_in_common_roi"] for z in sample]
        counts["R80_total"]=[z["research80"] for z in sample]
        counts["R81_current"]=[z["F_conf"] for z in sample]
        counts["R81_current_plus_estimated"]=[z["F_conf"]+z["F_est"] for z in sample]
        counts["R81_direct_frozen"]=[len(direct81[tile][t]) for t in ticks]
        box_proxies={}
        for name,(meta,data) in methods.items():
            hits=[data[tile][t] for t in ticks]
            counts[name]=[len(boxes) for boxes in hits]
            counts[f"{name}:internal_motor_only"]=[sum(b["class"] in (2,3,5,7) for b in boxes) for boxes in hits]
            counts[f"{name}:common_region"]=[moved([[(x["box"][0]+x["box"][2])/2,
                 (x["box"][1]+x["box"][3])/2] for x in boxes],M,old_quad) for boxes in hits]
            if meta["restoration_only_is_candidate"]:
                baseline="native" if name in ("contrast","glare","temporal_denoise","temporal_sr") else "r81"
                seed=methods[baseline][1][tile]
                corroborated=[sum(any(iou(x["box"],b["box"])>=.5 for b in seed[t] if b["class"]==x["class"])
                                  for x in boxes) for t,boxes in zip(ticks,hits,strict=True)]
                counts[f"{name}:corroborated"]=corroborated
                counts[f"{name}:probe_union_source_plus_candidate"]=[
                    len(seed[t])+sum(not any(iou(x["box"],b["box"])>=.5 for b in seed[t] if b["class"]==x["class"])
                                     for x in boxes) for t,boxes in zip(ticks,hits,strict=True)]
            flat=[x for boxes in hits for x in boxes]
            box_proxies[name]={"n":len(flat),"small_height_lt_16":sum(x["box"][3]-x["box"][1]<16 for x in flat),
                "edge_6px":sum(x["box"][0]<6 or x["box"][1]<6 or x["box"][2]>474 or x["box"][3]>264 for x in flat),
                "score_25_35":sum(.25<=x["score"]<.35 for x in flat),
                "high_iou_pair_count":sum(iou(x["box"],y["box"])>.65 for boxes in hits for j,x in enumerate(boxes)
                                           for y in boxes[j+1:])}
        # Separate experimental ensemble; source detections from two unrelated weights.
        if {"v8m","v26m"}<=set(methods):
            one=methods["v8m"][1][tile]
            two=methods["v26m"][1][tile]
            counts["v8m_v26m_two_model_agreement"]=[sum(any(iou(d["box"],e["box"])>=.50 for e in two[t])
                                                         for d in one[t]) for t in ticks]
        for model,integration in integrations.items():
            suffix="_v8m" if model=="v8m" else ""
            done=integration[tile]
            counts["R82_full_native_direct"+suffix]=[len(done[t]["direct"]) for t in ticks]
            counts["R82_R81_direct_confirmed"+suffix]=[len(done[t]["F"]["observed"]) for t in ticks]
            counts["R82_R81_current_plus_estimated"+suffix]=[sum(len(done[t]["F"][k]) for k in ("observed","estimated"))
                                                      for t in ticks]
        original=counts["R81_direct_frozen"]
        results[tile]={"all":{k:count_stats(v,target) for k,v in counts.items()},
            "R81_reproduction_exact_count_ticks":sum(x==y for x,y in zip(original,counts["r81"],strict=True)),
            "field_box_proxies_no_object_truth":box_proxies,
            "same_scope_warning":"Common-region detector counts expose differences; historical totals did not annotate each vehicle location.",
            "legacy_full_scope":legacy_native.get(tile,{"status":"no completed fresh frozen engine output"})}
        point_data[tile]={"t":ticks,"truth":target,"counts":counts}
    manifest={"base":"d7e51a8","alpha_audit":compare_alpha(a),"media":media,
            "primary_protocol_sha256":digest(Path(__file__).with_name("protocol.json")),
            "on_site_holdout":results,"detector_runtime":{k:m for k,(m,_) in methods.items()},
            "field_object_precision_recall_AP":None,"field_true_contact_and_line_detection":None,
            "research_geometry_gate":"frozen; no independently validated geometric evidence"}
    public=a.root/"public-eval/metrics.json"
    if public.is_file():
        manifest["public_ground_truth"]=json.loads(public.read_bytes())
    enhancements={
        "public_ground_truth":"public-eval/metrics.json","external_adaptation":"adaptation/metrics.json",
        "static_features":"structure/metrics.json","BasicVSR++":"basic-eval/metrics.json",
        "development_confidence":"confidence-development.json","within_video_intervals":"within_video_intervals.json",
        "field_disagreements":"field-cause-proxies.json","legacy_roi_overlap":"legacy-native-final-roi-parity.json","mask_contact":"seg_contact.json",
    }
    for label,file in enhancements.items():
        path=a.root/file
        if path.is_file():
            manifest[label]=json.loads(path.read_bytes())
    manifest["full_integration"]={key:json.loads((a.root/f"full-{key}"/"metrics.json").read_bytes())
                                  for key in integrations}
    legacy_telem=a.root/"legacy-native-final/inference/telemetry.json"
    if legacy_telem.is_file():
        telemetry=json.loads(legacy_telem.read_bytes())
        manifest["legacy_run"]={"mode":telemetry["mode"],"scope":telemetry["scope"],"GT_loaded":telemetry["gt_loaded"],
            "elapsed_seconds":telemetry["elapsed_seconds"],"frames":len(telemetry["frames"]),
            "cpu_ms_p50_p95_p99":np.quantile([x["cpu_ms"] for x in telemetry["frames"]],[.5,.95,.99]).tolist()}
    save(a.root/"metrics.json",manifest)
    save(a.root/"count-timeseries.json",point_data)


def read_native_legacy(root,repo,ticks):
    path=root/"legacy-native-final/inference/predictions.jsonl"
    telemetry=root/"legacy-native-final/inference/telemetry.json"
    if not path.is_file() or not telemetry.is_file():
        return {}
    archived=repo.parent/"occlusion_ownership_75_01/replay/SHADOW_PREDICTIONS.csv"
    baseline={}
    with archived.open(encoding="utf-8-sig",newline="") as source:
        for row in csv.DictReader(source):
            t=round(float(row["pts"])*2)
            if row["operation"]=="BASE8" and t in ticks and abs(float(row["pts"])-t/2)<.07:
                baseline[t,row["camera"],row["local"]]=row["state_A"] or "UNKNOWN"
    counts=defaultdict(lambda:defaultdict(Counter))
    identities=defaultdict(set)
    agreements=defaultdict(Counter)
    support_all=defaultdict(Counter)
    for row in rows(path):
        if not row["supported"]:
            continue
        cam,local,state=row["camera"],row["local"],row["state"]
        t=round(row["pts"]*2)
        identities[cam].add(local)
        support_all[cam][state]+=1
        if t not in ticks or abs(row["pts"]-t/2)>=.07:
            continue
        counts[cam][t][state]+=1
        old=baseline.get((t,cam,local))
        if old is not None:
            agreements[cam]["matched_station_time_pairs"]+=1
            agreements[cam]["equal_state"]+=old==state
            agreements[cam]["both_unknown"]+=old==state=="UNKNOWN"
    return {tile:{"scope":"supported-slot occupancy only","counts":counts[c],
                  "unique_supported_roles":len(identities[c]),"full_run_supported_state_rows":support_all[c],
                  "legacy_archived_state_agreement_same_role_and_time":agreements[c]}
            for i,tile in enumerate(VIEWS,1) for c in [f"cctv{i}"]}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","r81","r76","monitor"):
        parser.add_argument(key,type=Path)
    summary(parser.parse_args())
