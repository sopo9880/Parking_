"""Reproduce D and retain causal evidence prior to reading Work or history."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"study-presence-memory"))
from observe import EvidenceStream, CounterFeed, CAMS, frame_features, make_edges
from presence import Presence
from source import CLOCK, Source, digest, read, save


class RecordedStream(EvidenceStream):
    def __init__(self,*args):
        super().__init__(*args)
        self.local_observations={}

    def follow(self,chain,point,competing_sources,competing_destinations):
        previous=chain.last
        super().follow(chain,point,competing_sources,competing_destinations)
        token=self.chains[id(chain)][0]
        self.local_observations.setdefault(token,[previous]).append(point)


def build_raw(src,end,cfg):
    sample=[(t,src.index[t],row) for t,row in src.rows.items() if t<=end and round(t*10)%2==0]
    streams={}
    for n,cam in enumerate(CAMS):
        frames=frame_features(sample,src.gray,n,5)
        edges,_=make_edges(frames,src.gray,n,5,cfg)
        streams[cam]=RecordedStream(cam,5,frames,edges,cfg)
    return streams


def run(root,prior,dense_folder,out):
    cv.setNumThreads(2)
    start=perf_counter()
    a=prior/"inference-local.json"
    b=dense_folder/"dense-packets-local.json"
    if digest(a)!=read(prior/"seal.json")["sha256"] or digest(b)!=read(dense_folder/"seal.json")["dense_sha256"]:
        raise ValueError("Prior event and dense seals must agree")
    prev=read(a)
    src=Source(root)
    if src.fingerprint!=prev["input"]:
        raise ValueError("Wrong archived data")
    config=read(HERE/"protocol.json")
    limit=config["memory_observation_end_s"]
    dense=read(b)["fps"]
    signal={t:{cam:{"active_frames":sum(dense[str(f)][str(t)][cam]["active_frames"] for f in (2,5))}
               for cam in CAMS} for t in CLOCK if t<=limit}
    streams=build_raw(src,limit,read(BASE/"study-temporal-field"/"protocol.json"))
    feed=CounterFeed(src,signal,read(BASE/"study-unsigned-events"/"protocol.json"),False)
    presence=Presence(read(BASE/"study-presence-memory"/"protocol.json"))
    offset=0
    snapshots={}
    for t in CLOCK:
        if t>limit:
            break
        for stream in streams.values():
            stream.advance(t)
        events={key:(e,stream.current_status(e,t)) for stream in streams.values()
                for key,e in stream.episodes.items()}
        feed.update(t,events,[])
        metadata={}
        for camera,stream in streams.items():
            for key,event in stream.episodes.items():
                details,links=stream.evidence(key,t)
                presence.observe(key,details,links,t)
                metadata[key]={"camera":camera,"path":event["path"],"last_detection":event["last_detection"],
                    "release":event["released"],"first_motion":event["first_motion"],
                    "direction_available":dict(event["first_direction"]),"origin":details,
                    "state":stream.current_status(event,t),"presence":presence.aliases[key],
                    "chain":stream.associations[key]}
        new=feed.counter.state["K"][offset:]
        for row in new:
            presence.proposal(row)
        offset+=len(new)
        snapshots[str(t)]={"events":metadata,
            "D_decisions":[r for r in presence.ledger if r["t"]==t],
            "K_decisions":new,"cross_hypotheses":feed.counter.state["packets"][-1]["cross_hypotheses"]}
        if t==180:
            if presence.ledger!=prev["cut_180"]["D"]:
                raise ValueError("Frozen D short replay changed")
    out.mkdir(parents=True,exist_ok=True)
    target=out/"observations-local.json"
    save(target,{"input":src.fingerprint,"prior":digest(a),"snapshots":snapshots,
         "local_chains":{cam:stream.local_observations for cam,stream in streams.items()},
         "chain_status":{cam:stream.origins for cam,stream in streams.items()},
         "presence_trace":presence.trace,"protocol":config})
    save(out/"seal.json",{"sha256":digest(target),"elapsed_s":round(perf_counter()-start,3)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","prior","dense_folder","out"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
