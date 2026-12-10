"""Run five controlled comparisons on the first 180 seconds and seal locally."""
from collections import defaultdict
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv

from observe import BASE, HERE, CounterFeed, build, mature_paths
from presence import Presence
from source import Source, CAMS, CLOCK, digest, read, save
from stream import align


def audit(rows,events,origins,confirmed,cross):
    data=[]
    for row in rows:
        key=row["candidate"]
        event,_=events[key]
        base=origins[key]
        same_chain=[n for n,e in origins.items() if n!=key and e["chain"]==base["chain"]]
        hypotheses=[h for h in cross if key in (h["from"],h["to"]) and h["possible"]]
        balance=sum(r["delta"] for r in rows if r["episode"]==row["episode"])
        check=confirmed.get(key,[])
        data.append({"t":row["t"],"delta":row["delta"],"move":key,"episode":row["episode"],
            "accounting_balance_for_B_episode":balance,"initial_chain":base["initial_chain"],
            "first_chain_detection":base["first_detection"],"prior_stationary_s":base["before_motion_stationary_s"],
            "another_motion_on_same_local_chain":bool(same_chain),"other_local_motion_count":len(same_chain),
            "other_camera_hypothesis":bool(hypotheses),"later_linked_detection":base["last_detection"]>row["last_pixel"],
            "observed_after_publication":base["last_detection"]>row["t"],
            "outward_observed": "-1" in event["first_direction"],"confirmed_local_paths":len(check),
            "verified_physical_entrance_exit":None,"detector_identity_ground_truth":None})
    return data


def run(root,previous,unsigned,dense_folder,out):
    cv.setNumThreads(2)
    start=perf_counter()
    file=previous/"inference-local.json"
    if digest(file)!=read(previous/"seal.json")["sha256"]:
        raise ValueError("The stage-five evidence baseline is not sealed")
    baseline=read(file)
    if baseline["end"]!=180:
        raise ValueError("Study is limited to the first 180 seconds")
    dense_file=dense_folder/"dense-packets-local.json"
    if digest(dense_file)!=read(dense_folder/"seal.json")["dense_sha256"]:
        raise ValueError("Dense observations differ from the seal")
    previous_graph=unsigned/"inference-local.json"
    if digest(previous_graph)!=read(unsigned/"seal.json")["sha256"]:
        raise ValueError("Unsigned path baseline differs from the seal")
    src=Source(root)
    if src.fingerprint!=baseline["input"]:
        raise ValueError("Detections or derived inputs differ")
    cfg=read(HERE/"protocol.json")
    unsigned_cfg=read(BASE/"study-unsigned-events"/"protocol.json")
    dense=read(dense_file)["fps"]
    signal={t:{cam:{"active_frames":sum(dense[str(f)][str(t)][cam]["active_frames"] for f in (2,5))}
               for cam in CAMS} for t in CLOCK if t<=180}
    streams=build(src,180,read(BASE/"study-temporal-field"/"protocol.json"))
    quick=CounterFeed(src,signal,unsigned_cfg,False)
    delayed=CounterFeed(src,signal,unsigned_cfg,False)
    memory={key:Presence(cfg,key=="E") for key in "DE"}
    scheduled=defaultdict(list)
    for time,key,track in mature_paths(src,180):
        scheduled[time].append((key,track))
    visible_graph={}
    all_evidence={}
    confirmed=defaultdict(list)
    b_cursor=0
    for end in CLOCK[:37]:
        for stream in streams.values():
            stream.advance(end)
        events={key:(event,stream.current_status(event,end)) for stream in streams.values()
                for key,event in stream.episodes.items()}
        for key,track in scheduled[end]:
            e={"camera":track["camera"],"path":track["path"],"released":track["available_s"]}
            visible_graph[key]=(e,track["reason"])
        delayed.update(end,visible_graph,[])
        quick.update(end,events,[])
        for stream in streams.values():
            for key in stream.episodes:
                e,links=stream.evidence(key,end)
                all_evidence[key]=e
                for engine in memory.values():
                    engine.observe(key,e,links,end)
        b_rows=quick.counter.state["K"]
        for row in b_rows[b_cursor:]:
            for engine in memory.values():
                engine.proposal(row)
        b_cursor=len(b_rows)
        for gid,track in scheduled[end]:
            matches=align({k:pair[0] for k,pair in events.items()},track,cfg["confirmed_overlap_detections"])
            for key,n,conflicts in matches:
                confirmed[key].append({"at":end,"graph":gid,"shared":n,"contradictory":conflicts})
        for engine in memory.values():
            engine.validate(end,scheduled[end],events)
    if quick.counter.state["K"]!=baseline["rows"]["B"]:
        raise ValueError("Capture instrumentation changed B")
    truthfree={
        "end":180,"baseline_hash":digest(file),"input":src.fingerprint,
        "rows":{"A":baseline["rows"]["A"],"B":quick.counter.state["K"],"C":delayed.counter.state["K"],
                **{k:v.ledger for k,v in memory.items()}},
        "presence":{k:{"trace":v.trace,"entities":v.entities} for k,v in memory.items()},
        "delayed_episodes":list(visible_graph),
        "baseline_diagnostics":audit(quick.counter.state["K"],events,all_evidence,confirmed,
                   [h for packet in quick.counter.state["packets"] for h in packet["cross_hypotheses"]]),
        "direction_schedule":[r for block in baseline["streams"] if block["fps"]==5
                              for r in block["direction_schedule"]]}
    out.mkdir(parents=True,exist_ok=True)
    path=out/"inference-local.json"
    save(path,truthfree)
    save(out/"seal.json",{"sha256":digest(path),"elapsed_s":round(perf_counter()-start,3),
                          "code":{p.name:digest(p) for p in (HERE/"protocol.json",HERE/"presence.py",
                                                              HERE/"pilot6.py",HERE/"observe.py")}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","previous","unsigned","dense_folder","out"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
