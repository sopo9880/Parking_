"""Paired audit of the two historically reported bottom-right MAEs."""
import argparse
import csv
from collections import Counter
from pathlib import Path


from detect82 import iou
from frames82 import VIEWS,save
from observe83 import checksum,load,stream


def audit(root,r81,r82,r83,labels):
    data82=load(r82/"count-timeseries.json")
    data81=load(r81/"historical/historical-points.json")
    with labels.open(encoding="utf-8-sig",newline="") as source:
        csv_rows=list(csv.DictReader(source))
    actual82=load(r82/"full-v8m/metrics.json")
    sampled82=load(r82/"sweep/v8m/metrics.json")
    native83=load(r83/"observations/manifest.json")
    verified={}
    for tile in VIEWS:
        h83=load(r83/"evaluation-final"/f"{tile}-historical.json")["counts"]
        hist=data81[tile]["historical"]
        wanted={r["tick"] for r in hist}
        a={x["frame"]:x for x in h83}
        if [x["tick"] for x in hist]!=data82[tile]["t"] or [x["truth"] for x in hist]!=data82[tile]["truth"]:
            raise ValueError("Historical target mismatch")
        legacy_tracks={}
        audit_counts=Counter()
        for r,b in zip(stream(r82/"full-v8m"/f"{tile}.jsonl"),stream(r83/"observations"/f"{tile}.jsonl"),strict=True):
            if r["frame"]!=b["frame"]:
                raise RuntimeError("Original frame mismatch")
            audit_counts["frames"]+=1
            audit_counts["identical_counts"]+=len(r["direct"])==len(b["direct"])
            audit_counts["identical_box_rows"]+=r["direct"]==b["direct"]
            if r["frame"] in wanted:
                legacy_tracks[r["frame"]]=r["direct"]
        sweep={x["frame"]:x["boxes"] for x in stream(r82/"sweep/v8m/predictions.jsonl") if x["tile"]==tile and x["frame"] in wanted}
        paired=[]
        for ref in hist:
            t=ref["tick"]
            box=legacy_tracks[t]
            compare=sweep[t]
            truth=ref["truth"]
            if a[t]["truth"]!=truth or a[t]["B_direct"]!=len(box):
                raise ValueError("Study 83 score disagrees with full track")
            if len(box)!=len(compare):
                same=max((iou(x["box"],y["box"]) for x in box for y in compare),default=0)
                paired.append({"frame":t,"timestamp_seconds":t/2,"truth":truth,
                    "sweep":len(compare),"full":len(box),"min_total_match_check_max_iou":float(same),
                    "absolute_error_delta":abs(len(box)-truth)-abs(len(compare)-truth),
                    "sweep_only_boxes":[x for x in compare if not any(iou(x["box"],y["box"])>.5 for y in box)],
                    "full_only_boxes":[x for x in box if not any(iou(x["box"],y["box"])>.5 for y in compare)]})
        sweep_errors=sum(abs(len(sweep[t])-a[t]["truth"]) for t in sorted(wanted))
        full_errors=sum(abs(len(legacy_tracks[t])-a[t]["truth"]) for t in sorted(wanted))
        verified[tile]={"sample_count":len(hist),"missing_sweep":len(wanted-sweep.keys()),"missing_full":len(wanted-legacy_tracks.keys()),
          "sweep_abs_error_sum":sweep_errors,"full_abs_error_sum":full_errors,
          "R82_sample_sweep_MAE":sweep_errors/len(hist),"R82_full_and_R83_MAE":full_errors/len(hist),
          "rounding":"reported round to 3 decimal places after averaging, no sample count rounding",
          "direct_parity":audit_counts,"non_matching_count_samples":paired}
    save(root/"r82-r83-audit.json",{"views":verified,"labels_sha256":checksum(labels),"historical_source_rows":len(csv_rows),
        "labels_sha_matches_R81":checksum(labels)==load(r81/"historical/metrics.json")["historical_sha256"],
        "R82_full_model_sha":actual82["weights_sha256"],"R82_sweep_model_sha":sampled82["weight_sha256"],
        "R83_model_sha":native83["registered"]["sha256"],"common_video_sha":native83["input_SHA256"],
        "batch_sample_path":3,"batch_full_path":12,"measurement":"same archived truth, exact 2fps frame index /2, same normalized panel ROI and class filter, detector-only rows",
        "interpretation":"R82 sweep and full replay are separate inference streams. Difference is observed at detector output, not label timestamps or MAE arithmetic; numerical cause across runtime/batch still requires isolated controls."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r81","r82","r83","labels"):
        p.add_argument(k,type=Path)
    audit(**vars(p.parse_args()))
