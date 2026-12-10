"""Audit the frozen D and test observation-backed presence follow-up."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv

from followup import HERE, BASE, Followup
from observe import CounterFeed, build, mature_paths
from presence import Presence
from pilot6 import audit
from source import Source, CAMS, CLOCK, digest, read, save
from stream import align


def snapshot(counter,d,test,events,evidence,confirmed,cross,end):
    proposals=counter.counter.state["K"]
    audit_b=audit(proposals,events,evidence,confirmed,cross)
    event_balance=defaultdict(int)
    for row in d.ledger:
        event_balance[row["presence"]]+=row["delta"]
    dispositions={(r["move"],r["delta"]):r["status"] for r in d.trace if "status" in r}
    for row in audit_b:
        row["D_presence"]=d.aliases[row["episode"]]
        row["D_presence_balance"]=event_balance[row["D_presence"]]
        row["D_disposition"]=dispositions[row["episode"],row["delta"]]
    potential={k for h in cross if h["possible"] for k in (h["from"],h["to"])}
    latest={}
    for r in counter.counter.state["pilot_trace"]:
        if r["arm"]=="K" and r["phase"]=="exit":
            latest[r["path"]]=r["reason"]
    records={}
    for pid,entity in d.entities.items():
        moves=entity["episodes"]
        items=[]
        for key in moves:
            event,status=events[key]
            origin=evidence[key]
            items.append({"move":key,"camera":event["camera"],"first_box":event["path"][0][1][:4],
                          "first_pixel":event["first_detection"],"initial_chain":origin["initial_chain"],
                          "prior_stationary_s":origin["before_motion_stationary_s"],
                          "first_motion":event["first_motion"],"last_observation":event["last_detection"],
                          "current_delivery_status":status,"outward":event["first_direction"].get("-1"),
                          "last_direction_xy":event["direction_xy"],"other_camera_candidate":key in potential,
                          "confirmed_paths":list(confirmed.get(key,())),"K_last_exit_branch":latest.get(key),
                          "K_debit_proposed":any(r["delta"]<0 and r["candidate"]==key for r in proposals)})
        records[pid]={"origin_state":entity["state"],"last_observation":entity["last_observation"],
                      "balance":event_balance[pid],"movements":items}
    return {"at":end,"B":audit_b,"D_presence_records":records,
            "F_followup":test.followup.copy(),"D":d.ledger.copy(),"F":test.ledger.copy()}


def run(root,prior,dense_folder,output):
    cv.setNumThreads(2)
    start=perf_counter()
    reference_file=prior/"inference-local.json"
    if digest(reference_file)!=read(prior/"seal.json")["sha256"]:
        raise ValueError("Frozen D failed seal")
    dense_file=dense_folder/"dense-packets-local.json"
    if digest(dense_file)!=read(dense_folder/"seal.json")["dense_sha256"]:
        raise ValueError("Dense image observations failed seal")
    reference=read(reference_file)
    src=Source(root)
    if src.fingerprint!=reference["input"]:
        raise ValueError("Input archive differs from frozen D")
    cfg=read(HERE/"protocol.json")
    baseline_cfg=read(BASE/"study-presence-memory"/"protocol.json")
    dense=read(dense_file)["fps"]
    signal={t:{cam:{"active_frames":sum(dense[str(f)][str(t)][cam]["active_frames"] for f in (2,5))}
               for cam in CAMS} for t in CLOCK}
    scheduled=defaultdict(list)
    for tick,key,track in mature_paths(src,cfg["end_s"]):
        scheduled[tick].append((key,track))
    streams=build(src,cfg["end_s"],read(BASE/"study-temporal-field"/"protocol.json"))
    print(f"Prepared cached causal edges in {perf_counter()-start:.1f}s",flush=True)
    feed=CounterFeed(src,signal,read(BASE/"study-unsigned-events"/"protocol.json"),False)
    d=Presence(baseline_cfg)
    f=Followup({**baseline_cfg,**cfg})
    evidence={}
    confirmed=defaultdict(list)
    cut=None
    consumed=0
    for end in CLOCK:
        if end>cfg["end_s"]:
            break
        for stream in streams.values():
            stream.advance(end)
        events={key:(event,stream.current_status(event,end)) for stream in streams.values()
                for key,event in stream.episodes.items()}
        feed.update(end,events,[])
        for stream in streams.values():
            for key in stream.episodes:
                e,links=stream.evidence(key,end)
                evidence[key]=e
                d.observe(key,e,links,end)
                f.observe(key,e,links,end)
        proposals=feed.counter.state["K"]
        for row in proposals[consumed:]:
            d.proposal(row)
            f.proposal(row)
        consumed=len(proposals)
        hypotheses=feed.counter.state["packets"][-1]["cross_hypotheses"]
        open_cross={key for h in hypotheses if h["possible"] for key in (h["from"],h["to"])}
        for gid,track in scheduled[end]:
            matches=align({key:pair[0] for key,pair in events.items()},track,2)
            for key,count,conflicts in matches:
                confirmed[key].append({"clock":end,"graph":gid,"shared":int(count),"conflicts":int(conflicts)})
            f.inspect(end,gid,track,events,open_cross)
        if end==cfg["audit_cut_s"]:
            if proposals!=reference["rows"]["B"] or d.ledger!=reference["rows"]["D"]:
                raise ValueError("Frozen B or D did not reproduce at 180 seconds")
            cut=snapshot(feed,d,f,events,evidence,confirmed,
                [h for pkt in feed.counter.state["packets"] for h in pkt["cross_hypotheses"]],end)
        if end%180==0 or end==cfg["end_s"]:
            print(f"{end}s: D {len(d.ledger)}, F {len(f.ledger)}, elapsed {perf_counter()-start:.1f}s",flush=True)
    if cut is None:
        raise ValueError("Short-window audit is missing")
    out=snapshot(feed,d,f,events,evidence,confirmed,
        [h for pkt in feed.counter.state["packets"] for h in pkt["cross_hypotheses"]],end)
    directions=[r for stream in streams.values() for r in stream.direction_schedule]
    output.mkdir(parents=True,exist_ok=True)
    file=output/"inference-local.json"
    save(file,{"config":cfg,"input":src.fingerprint,"reference":digest(reference_file),
               "direction_schedule":directions,"cut_180":cut,"entire":out})
    save(output/"seal.json",{"sha256":digest(file),"elapsed_s":round(perf_counter()-start,3),
                              "code":{n:digest(HERE/n) for n in ("run7.py","followup.py","protocol.json")}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","prior","dense_folder","output"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
