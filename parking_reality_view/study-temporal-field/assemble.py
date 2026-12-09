"""Seal local replay outputs and create explicitly provisional count series."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from run_field import CAMS, MODES, read, save, digest
from zones import probe

TIMES=list(range(0,1231,10))


def event_counts(intervals):
    return [18+sum(row["delta"] for row in intervals if row["time"]<=t) for t in TIMES]


def steps(track):
    bins={}
    for (a,x),(b,y) in zip(track["path"],track["path"][1:]):
        if not .18<=b-a<=1.05:
            continue
        xy=(np.asarray(y[:2])+y[2:4]-x[:2]-x[2:4])*.5
        scale=max(15,x[2]-x[0],y[2]-y[0])
        bins.setdefault(round(2*b),[]).append(float(np.linalg.norm(xy)/scale/(b-a)))
    return {key:float(np.median(values)) for key,values in bins.items()}


def hypotheses(paths):
    """Research proposals only; camera coordinates and facility endpoints are unverified."""
    memo=[steps(r) for r in paths]
    matching=Counter()
    alternatives=defaultdict(list)
    simultaneous=[]
    sequential=[]
    for i,j in combinations(range(len(paths)),2):
        a,b=paths[i],paths[j]
        if a["camera"]==b["camera"]:
            continue
        common=False
        for lag in (-2,-1,0,1,2):
            correlated=[(v,memo[j][tick+lag]) for tick,v in memo[i].items() if tick+lag in memo[j]]
            if len(correlated)<8:
                continue
            common=True
            x,y=np.asarray(correlated).T
            if min(x.std(),y.std())>=.08 and ((x>.2)&(y>.2)).sum()>=4 and np.corrcoef(x,y)[0,1]>=.87:
                simultaneous.append({"left":a["id"],"right":b["id"],"lag_s":lag/2,
                                     "state":"PROVISIONAL_BEHAVIOR_ONLY"})
                alternatives[a["id"]].append(b["id"])
                alternatives[b["id"]].append(a["id"])
                break
        matching["synchronized_comparisons"]+=common
        x,y=(a,b) if a["last_s"]<b["last_s"] else (b,a)
        gap=y["first_s"]-x["last_s"]
        if (0<=gap<=8 and x["route"].endswith("E") and y["route"].startswith("E")):
            sequential.append({"from":x["id"],"to":y["id"],"gap_s":gap,"state":"UNRESOLVED_HANDOFF"})
    return {"simultaneous":simultaneous,"sequential":sequential,"verified":0,
            "tested_with_shared_speed":matching["synchronized_comparisons"],
            "competing_tracks":sum(len(options)>1 for options in alternatives.values())}


def combine(experiment,output):
    method={}
    for fps in (2,5):
        work=experiment/f"{fps}fps"
        seal=read(work/"seal.json")
        if seal["samples"]!=fps*1230+1 or seal["camera_keys"]!=list(CAMS):
            raise ValueError("Incomplete camera replay")
        if any(digest(work/k)!=v for k,v in seal["results"].items()):
            raise ValueError("A saved camera replay differs from its seal")
        recorded={}
        for mode in MODES:
            entries=[]
            counts={}
            traces=[]
            for camera in CAMS:
                entry=read(work/f"{camera}-{mode}.json")
                entries.append({k:entry[k] for k in ("camera","statistics","graph","runtime")})
                if [row["t"] for row in entry["samples"]]!=TIMES:
                    raise ValueError("Camera sample clock differs")
                counts[camera]=entry["samples"]
                for i,r in enumerate(entry["movements"]):
                    traces.append({**r,"id":f"{camera}:{i}","camera":camera})
            events=[{"time":r["proposal_s"],"observed":r["last_s"],"delta":1 if r["route"]=="EAP" else -1,
                      "camera":r["camera"],"local_motion":r["id"],"status":"CAMERA_ROUTE_ESTIMATE"}
                    for r in traces if r["route"] in ("EAP","PAE") and r["proposal_s"] is not None]
            sample={kind:{cam:[r["observed"]+(r["pixel_support_only"] if kind=="assisted" else 0)
                               for r in rows] for cam,rows in counts.items()} for kind in ("raw","assisted")}
            totals={kind:np.sum(list(values.values()),axis=0,dtype=int).tolist() for kind,values in sample.items()}
            range_lower=np.max(list(sample["raw"].values()),axis=0).tolist()
            fusion=hypotheses(traces) if mode in ("temporal","offline") else None
            record={"cameras":entries,"tracks":traces,"events":sorted(events,key=lambda r:r["time"]),
                    "counts_by_camera":sample,"panel_sum":totals,
                    "seeded_relative":{k:[18+value-series[0] for value in series] for k,series in totals.items()},
                    "seeded_events":event_counts(events),
                    "detected_identity_range_only":[range_lower,totals["raw"]],
                    "fusion":fusion,"confirmed_facility_events":0,"corrections":0}
            recorded[mode]=record
        method[str(fps)]={"seal":digest(work/"seal.json"),"environment":seal["environment"],"modes":recorded}
    save(output,{"times":TIMES,"policy_seed":18,"fps":method})
    save(output.with_name("inference-seal.json"),{"inference_file":output.name,"sha256":digest(output)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment",type=Path)
    cli.add_argument("output",type=Path)
    combine(**vars(cli.parse_args()))
