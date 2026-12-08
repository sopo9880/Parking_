"""Post-fit comparison with historical per-camera counts only."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

import numpy as np

from assess import load
from collect80 import VIEWS, dump
from functional import windows
from motion import read_tracks


def seconds(timestamp):
    value=0.
    for field in timestamp.split(":"):
        value=value*60+float(field)
    return value


def run(labels,tracks,topology,out):
    data=read_tracks(tracks/"observations.jsonl")
    truth_path=labels.read_bytes()
    with labels.open(encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    samples=[(round(seconds(r["timestamp"])*2),r) for r in rows]
    report={"reference_sha256":hashlib.sha256(truth_path).hexdigest(),"scope":"historical per-camera count columns only",
            "views":{},"unique_across_cameras_evaluated":False,"slot_identity_ground_truth":None}
    for i,tile in enumerate(VIEWS,start=1):
        base=Counter(r["frame"] for vehicle in data[tile].values() for r in vehicle)
        function=load(topology/tile/"replay.json")
        points=[]
        for t,row in samples:
            if not any(a<=t<b for _,a,b in windows("val")) or t>=len(function):
                continue
            truth=int(row[f"cctv{i}_count"])
            points.append({"frame":t,"historical_count":truth,"baseline_count":base[t],
                           "functional_count_includes_inferred":len(function[t]),
                           "inferred_count":sum(x["provenance"]=="inferred_stationary" for x in function[t])})
        r={"matched_timestamp_count":len(points),"samples":points}
        for key in ("baseline_count","functional_count_includes_inferred"):
            error=np.asarray([row[key]-row["historical_count"] for row in points],dtype=float)
            r[key]={"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt((error**2).mean())),
                    "mean_signed_error":float(error.mean())} if len(error) else None
        report["views"][tile]=r
    dump(out,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("labels","tracks","topology","output"):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.labels,a.tracks,a.topology,a.output)
