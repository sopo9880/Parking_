"""First-180-second comparison. New decisions do not consume event or count labels."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE/"study-unsigned-events"))
from engine import Episodes, publish
from source import CLOCK, Source, digest, read, save


class Pilot(Episodes):
    def __init__(self, source, signal, cfg, state=None):
        super().__init__(source,signal,cfg,state)
        for arm in ("J","K"):
            self.state.setdefault(arm,[])
        self.state.setdefault("pilot_trace",[])

    def entry(self, key, row, end):
        if row["action"]==1:
            return "INWARD_MOVEMENT_PROVISIONAL"
        if row["behavior"]=="UNCONFIRMED_MOTION":
            return "MOTION_UNDERDETERMINED"
        if not row["ingress"]:
            return "NO_INWARD_DIRECTION"
        if row["origin"]!="NEW_APPEARANCE":
            return "PRIOR_VEHICLE_OR_ORIGIN_UNCERTAIN"
        if row["pause"]:
            return "PAUSE_OR_CONTINUATION"
        head=self.src.prefix(key,end)[:6]
        gaps=[b[0]-a[0] for a,b in zip(head,head[1:])]
        if not any(a<=1.05 and b<=1.05 for a,b in zip(gaps,gaps[1:])):
            return "INWARD_OBSERVATIONS_FRAGMENTED"
        return "INWARD_MOVEMENT_PROVISIONAL"

    def log_decision(self,ledger,key,end,delta,reason,row,episode=None):
        avail=self.catalog[key]["available"]
        if avail>end or row["last"]>end:
            raise ValueError("Decision consumed an unavailable path")
        return publish(ledger,key,end,delta,reason,row["last"],
                       episode=episode or key, first_pixel=row["first"],
                       path_available=avail, last_pixel=row["last"])

    def step(self,end):
        super().step(end)
        updates={key:e["updates"][-1] for key,e in self.state["episodes"].items()
                 if e["updates"] and e["updates"][-1]["t"]==end}
        possible={key for h in self.state["packets"][-1]["cross_hypotheses"] if h["possible"]
                  for key in (h["from"],h["to"])}
        for arm in ("J","K"):
            ledger=self.state[arm]
            trace=self.state["pilot_trace"]
            for key,row in updates.items():
                by_path={r["candidate"] for r in ledger}
                related=set(self.matching(key,by_path,end)) | {key}
                previous=[r for r in ledger if r["candidate"] in related]
                previous_positive={r["episode"] for r in previous if r["delta"]==1}
                # A fragment can overlap the arrival without overlapping the
                # departure fragment. Search by the resolved episode as well.
                previous_negative={r["episode"] for r in ledger if r["delta"]==-1 and
                                   (r in previous or r["episode"] in previous_positive)}
                status=self.entry(key,row,end)
                if status=="INWARD_MOVEMENT_PROVISIONAL":
                    # The same-event duplicate rule remains in force even if its count
                    # was later decremented. A new visit needs its own evidence/path.
                    if previous_positive or previous_negative:
                        status="SAME_EVENT_ALREADY_RECORDED"
                    else:
                        self.log_decision(ledger,key,end,1,status,row)
                        previous_positive.add(key)
                trace.append({"arm":arm,"path":key,"t":end,"phase":"entry","reason":status})

                if row["action"]==-1 and not previous:
                    self.log_decision(ledger,key,end,-1,row["behavior"],row)
                    trace.append({"arm":arm,"path":key,"t":end,"phase":"exit","reason":"G_DECREASE"})
                    continue
                if arm!="K" or not previous_positive:
                    continue
                result="NO_DIRECTIONAL_LOSS"
                if row["egress"]:
                    latest_continuation=any(updates[other]["last"]>row["last"]
                        for other in self.matching(key,updates,end))
                    if len(previous_positive)!=1:
                        result="COMPETING_PRIOR_INCREASES"
                    elif previous_negative:
                        result="EPISODE_ALREADY_DECREMENTED"
                    elif row["parking_times"] or end-row["last"]<self.cfg["decision_s"]:
                        result="VEHICLE_VISIBLE_OR_WAITING"
                    elif self.catalog[key]["end_type"]=="CONTINUED" or latest_continuation or key in possible:
                        result="CONTINUATION_OR_CROSS_CAMERA_HYPOTHESIS"
                    else:
                        parent=next(iter(previous_positive))
                        # Allow same-packet entry and exit when the causal path
                        # arrived as one unit, preserving both original decisions.
                        self.log_decision(ledger,key,end,-1,"COUNTED_EPISODE_DIRECTIONAL_LOSS",row,parent)
                        result="COUNTED_EPISODE_DIRECTIONAL_LOSS"
                trace.append({"arm":arm,"path":key,"t":end,"phase":"exit","reason":result})


def run(root, previous, inputs, out, end):
    prior_path=previous/"inference-local.json"
    packet_path=inputs/"dense-packets-local.json"
    if digest(prior_path)!=read(previous/"seal.json")["sha256"]:
        raise ValueError("G and F baseline seal does not match")
    if digest(packet_path)!=read(inputs/"seal.json")["dense_sha256"]:
        raise ValueError("Dense packets not sealed")
    prior=read(prior_path)
    src=Source(root)
    if src.fingerprint!=prior["config"]["input"]:
        raise ValueError("Different path or detector archive")
    prior_cfg=BASE/"study-unsigned-events"/"protocol.json"
    dense=read(packet_path)["fps"]
    signal={t:{cam:{"active_frames":sum(dense[str(f)][str(t)][cam]["active_frames"]
                                     for f in (2,5))}
               for cam in dense["5"][str(t)]} for t in CLOCK if t<=end}
    config={"input":src.fingerprint,"previous_seal":digest(prior_path),"dense":digest(packet_path),
            "code":{p.name:digest(p) for p in (HERE/"pilot.py",HERE/"protocol.json")}}
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/"checkpoint.json"
    old=read(checkpoint) if checkpoint.exists() else None
    if old and old["config"]!=config:
        raise ValueError("Checkpoint input or software mismatch")
    trial=Pilot(src,signal,read(prior_cfg),old["state"] if old else None)
    if trial.state["cursor"]>end:
        raise ValueError("Use a new directory for a shorter run")
    for t in CLOCK:
        if trial.state["cursor"]<t<=end:
            trial.step(t)
            save(checkpoint,{"config":config,"state":trial.state})
    g=[r for r in prior["state"]["G"] if r["t"]<=end]
    if g!=trial.state["G"]:
        raise ValueError("G differs from baseline replay")
    f=[r for r in prior["baseline"] if r["t"]<=end]
    # Add matching diagnostics only after the state has completed, without Work.
    for row in f+g:
        key=row["candidate"]
        if row in f and row["parent"] is not None:
            continue
        if row in f:
            candidate=src.candidates[key]
            key=candidate["path_id"]
            row["path_available"]=candidate["source_t"]
        else:
            row["path_available"]=trial.catalog[key]["available"]
        path=src.prefix(key,row["t"])
        row["first_pixel"]=path[0][0] if path else None
    target=out/"inference-local.json"
    save(target,{"end":end,"config":config,"rows":{"F":f,"G":g,**{k:trial.state[k] for k in ("J","K")}},
                 "trace":trial.state["pilot_trace"]})
    save(out/"seal.json",{"sha256":digest(target)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","previous","inputs","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--end",type=int,choices=(180,1230),default=180)
    run(**vars(cli.parse_args()))
