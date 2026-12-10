"""Release observable paths to the same frozen K counter and seal the comparison."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import sys

import cv2 as cv

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"study-first-180"))
from pilot import Pilot
from source import CAMS, CLOCK, Source, close_at, digest, read, save
from core import frame_features, make_edges
from stream import CameraStream, align, reconcile


class CounterFeed:
    def __init__(self,src,signal,cfg,commit_graph):
        # Each counter has an isolated path registry. Raw frames remain shared.
        from copy import copy
        self.src=copy(src)
        self.src.paths={}
        self.src.candidates={}
        self.src.graphs={}
        self.src.parking=[]
        self.counter=Pilot(self.src,signal,cfg)
        self.graph=commit_graph
        self.validations=[]
        self.validation_links={}
        self.last_feed={}
        self.episodes={}
        self.state_directions=[]

    def update(self,end,events,ready):
        revised={}
        if self.graph:
            for version,key,cam,path,availability,reason in ready:
                matches=align({k:pair[0] for k,pair in events.items()},{"camera":cam,"path":path},2)
                record={"t":end,"link_available":availability,"options":len(matches),"status":"NO_OVERLAP"}
                if len(matches)>1:
                    record["status"]="AMBIGUOUS_OVERLAP"
                elif matches:
                    alias,shared,conflicts=matches[0]
                    record.update(status="AGREED" if not conflicts else "CONTRADICTED",
                                  shared=shared,conflicts=conflicts)
                    link=(alias,key,shared)
                    self.validation_links[key]=link
                    if not conflicts and reason=="STILL":
                        self.src.parking.append({"path_id":alias,"camera":cam,"at":end,"last":path[-1][0]})
                    if conflicts:
                        revised.setdefault(alias,[]).append((path,reason,key,availability))
                self.validations.append(record)
        for key,(event,status) in events.items():
            version=list(event["path"])
            if key in revised and len(revised[key])==1:
                path,reason,identity,ready_s=revised[key][0]
                old=self.episodes.get(key)
                if old and old.get("validated") is not None and old["validated"][0]>ready_s:
                    raise ValueError("Validation is out of order")
                self.episodes.setdefault(key,{})["validated"]=(ready_s,path,reason)
            evidence=self.episodes.setdefault(key,{})
            if "validated" in evidence:
                access,validated_path,reason=evidence["validated"]
                # A later contradictory observed continuation is kept as uncertainty,
                # rather than reattached solely by endpoint proximity.
                version=reconcile(version,validated_path,True)
                status=reason if reason in ("LOST","CONTINUED","STILL") else status
            marker=(len(version),version[-1][0],status,key in revised)
            if key not in self.counter.catalog:
                self.counter.register(key,event["camera"],event["released"],reason=status)
                self.counter.by_release[end].append(key)
            elif marker!=self.last_feed.get(key):
                self.counter.catalog[key]["end_type"]=status
                # This renews the current packet's review only for fresh observations
                # or an observed change in availability, not for an unchanged path.
                self.counter.state["episodes"][key]["first_release"]=end
            self.src.paths[key]=version
            self.last_feed[key]=marker
        self.counter.step(end)


def make_streams(src,frames_end,config):
    result={}
    for fps in (2,5):
        rows=[(t,src.index[t],boxes) for t,boxes in src.rows.items()
              if t<=frames_end and round(t*10)%(10//fps)==0]
        for k,cam in enumerate(CAMS):
            frames=frame_features(rows,src.gray,k,fps)
            edges,diag=make_edges(frames,src.gray,k,fps,config)
            result[fps,cam]=(CameraStream(cam,fps,frames,edges,config),diag)
    return result


def run(root, previous, old_unsigned, dense_folder, out, end):
    cv.setNumThreads(2)
    start=perf_counter()
    baseline=previous/"inference-local.json"
    if digest(baseline)!=read(previous/"seal.json")["sha256"] or read(baseline)["end"]!=180:
        raise ValueError("Need the verified 180-second K comparator")
    dense_file=dense_folder/"dense-packets-local.json"
    if digest(dense_file)!=read(dense_folder/"seal.json")["dense_sha256"]:
        raise ValueError("Dense foreground does not match the old seal")
    if digest(old_unsigned/"inference-local.json")!=read(old_unsigned/"seal.json")["sha256"]:
        raise ValueError("Baseline paths are not sealed")
    src=Source(root)
    old=read(baseline)
    if old["config"]["input"]!=src.fingerprint:
        raise ValueError("Inputs differ from the original K")
    dense=read(dense_file)["fps"]
    signal={t:{cam:{"active_frames":sum(dense[str(f)][str(t)][cam]["active_frames"] for f in (2,5))}
               for cam in CAMS} for t in CLOCK if t<=end}
    cfg=read(BASE/"study-unsigned-events"/"protocol.json")
    config=read(BASE/"study-temporal-field"/"protocol.json")
    build_started=perf_counter()
    streams=make_streams(src,end,config)
    build=perf_counter()-build_started
    counters={name:CounterFeed(src,signal,cfg,name=="C") for name in "BC"}
    original=Pilot(src,signal,cfg)
    commits=defaultdict(list)
    for i,track in enumerate(src.graphs[5]):
        if track["available_s"]<=end:
            commits[close_at(track["available_s"])].append(("5",f"5:{i}",track["camera"],track["path"],
                                                           track["available_s"],track["reason"]))
    for tick in CLOCK:
        if tick>end:
            break
        original.step(tick)
        for stream,_ in streams.values():
            stream.advance(tick)
        current={key:(e,stream.current_status(e,tick))
                 for (fps,_),(stream,_) in streams.items() if fps==5 for key,e in stream.episodes.items()}
        for feed in counters.values():
            feed.update(tick,current,commits[tick])
    primary=[r for r in original.state["K"] if r["t"]<=180]
    for row,ref in zip(primary,old["rows"]["K"],strict=True):
        if any(row[k]!=ref[k] for k in ("candidate","t","delta","episode","path_available")):
            raise ValueError("A no longer reproduces frozen K")
    out.mkdir(parents=True,exist_ok=True)
    payload={"end":end,"input":src.fingerprint,"baseline_hash":digest(baseline),
             "code":{name:digest(HERE/name) for name in ("run.py","stream.py","protocol.json")},
             "baseline_episodes":original.state["episodes"],
             "rows":{"A":original.state["K"],**{k:v.counter.state["K"] for k,v in counters.items()}},
             "streams":[{"fps":fps,"camera":cam,"events":stream.episodes,"edge_metrics":diag,
                        "links":stream.edges_count,"frames":len(stream.frames),
                        "direction_schedule":stream.direction_schedule}
                       for (fps,cam),(stream,diag) in streams.items()],
             "validation":counters["C"].validations,
             "validated_episodes":len({r[0] for r in counters["C"].validation_links.values()})}
    path=out/"inference-local.json"
    save(path,payload)
    save(out/"seal.json",{"sha256":digest(path),"runtime_s":round(perf_counter()-start,3),
                         "cache_edge_build_s":round(build,3)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","previous","old_unsigned","dense_folder","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--end",type=int,choices=(180,1230),default=180)
    run(**vars(p.parse_args()))
