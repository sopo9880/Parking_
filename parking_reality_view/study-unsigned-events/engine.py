"""Causal adjudication of unsigned episodes using existing detector paths."""
from collections import defaultdict
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "study-separate-decisions"))
from source import (CAMS, center, close_at, descriptor, descriptor_distance, normalized,
                    same_camera_path, width)
from adjudicate import directional, motion_score, pause_inside, prior_parked_paths


def path_signature(path):
    if not path:
        return None
    first, last = path[0][1], path[-1][1]
    return {"direction_xy": [round(float(x), 2) for x in center(last)-center(first)],
            "width_ratio": round(width(last)/width(first), 3),
            "direction_change": bool(len(path) >= 5 and
                (center(path[len(path)//2][1])-center(first)) @
                (center(last)-center(path[len(path)//2][1])) < 0)}


def correction_kind(last_pixel, counted):
    return ("POST_DECISION_OBSERVATION" if last_pixel > counted
            else "LATE_LINK_OF_PRE_DECISION_OBSERVATIONS")


def publish(ledger, event_id, end, delta, reason, observed, parent=None, **evidence):
    if observed > end:
        raise ValueError("Observation is later than publication")
    ledger.append({"candidate":event_id, "t":end, "seen":observed, "delta":delta,
                   "reason":reason, "parent":parent, **evidence})


class Episodes:
    def __init__(self, src, signal, cfg, state=None):
        self.src, self.signal, self.cfg = src, signal, cfg
        self.state = state or {"cursor":-5,"episodes":{},"packets":[],"G":[],"H":[],"I":[]}
        self.catalog = {}
        self.by_release = defaultdict(list)
        for row in src.candidates.values():
            if row["source"] in ("ARCHIVED_C", "GRAPH_5"):
                self.register(row["path_id"], row["camera"], row["source_t"], row["id"])
        for fps, tracks in src.graphs.items():
            for idx, track in enumerate(tracks):
                if track["available_s"] <= 1230:
                    self.register(f"{fps}:{idx}", track["camera"], track["available_s"], reason=track["reason"])
        for episode in self.catalog.values():
            self.by_release[close_at(episode["available"])].append(episode["id"])

    def register(self, key, camera, available, proposal=None, reason=None):
        item = self.catalog.setdefault(key, {"id":key,"available":available,"camera":camera,
                                             "legacy_proposals":[],"end_type":None})
        item["available"] = min(item["available"], available)
        if proposal:
            item["legacy_proposals"].append({"id":proposal,"available":available})
        if reason:
            item["end_type"] = reason

    def observe(self, item, end):
        path = self.src.prefix(item["id"], end)
        if not path:
            return None
        camera = item["camera"]
        begin, last = path[0][0], path[-1][0]
        span, steps = motion_score(path)
        ingress, egress = directional(path,1), directional(path,-1)
        quiet = self.src.parked_before(camera,begin,path[0][1])
        initial = self.src.initial_chain(camera,quiet,path[0][1])
        earlier = prior_parked_paths(self.src,camera,path,end)
        paused = pause_inside(path)
        origin = ("INITIAL_PRESENT" if initial else "PREVIOUS_PARKING" if len(earlier)==1 else
                  "STATIONARY_ORIGIN" if len(quiet)>=self.cfg["stationary_witnesses"] else
                  "NEW_APPEARANCE" if ingress else "UNKNOWN")
        # Post-motion settlement must be re-observed in detector pixels at the endpoint.
        stopped = []
        if steps>=2:
            # Start with the first sampling tick strictly after the last path point.
            for i in range(int(last*2)+1, min(int(end*2),int((last+3)*2))+1):
                t = i/2
                box = self.src.historical_box(camera,t,path[-1][1])
                if box is not None and descriptor_distance(self.src,camera,path[-1],(t,box))>=.74:
                    stopped.append(t)
                else:
                    stopped.clear()
                if len(stopped)>=self.cfg["stationary_witnesses"]:
                    break
        parked = len(stopped)>=self.cfg["stationary_witnesses"]
        active = sum(self.signal[k][camera]["active_frames"] for k in self.signal
                     if close_at(begin)<=k<=min(close_at(last),end))
        moving = steps>=2 and span>=.25 and active>0
        if not moving:
            behavior, delta = "UNCONFIRMED_MOTION", 0
        elif parked:
            behavior = "ARRIVED_AND_PARKED" if origin=="NEW_APPEARANCE" else "PARKING_OR_INTERNAL_MOVE"
            delta = int(behavior=="ARRIVED_AND_PARKED")
        elif end-last<self.cfg["decision_s"]:
            behavior, delta = "MOVING_OR_OCCLUDED", 0
        elif ingress and egress:
            behavior, delta = "PASS_THROUGH_OR_OCCLUSION", 0
        elif egress and origin in ("INITIAL_PRESENT","PREVIOUS_PARKING","STATIONARY_ORIGIN") and item["end_type"]!="CONTINUED":
            behavior, delta = "DIRECTIONAL_LOSS_AFTER_STATIONARY_ORIGIN", -1
        else:
            behavior, delta = "UNRESOLVED_LOSS", 0
        return {"t":end,"first":begin,"last":last,"evidence_s":max([last,*stopped]),
                "camera":camera,"origin":origin,"behavior":behavior,"action":delta,
                "ingress":ingress,"egress":egress,"pause":paused,"parking_times":stopped if parked else [],
                "motion_steps":steps,"span":round(span,3),"observations":len(path),"shape":path_signature(path)}

    def handoffs(self, assessments, end):
        hypotheses = defaultdict(list)
        motion = [(key,row) for key,row in assessments.items()
                  if row["motion_steps"]>=2 and row["span"]>=.25]
        for left,a in motion:
            if not a["egress"] or end-a["last"]>self.cfg["cross_gap_s"]+self.cfg["review_s"]:
                continue
            for right,b in motion:
                gap = b["first"]-a["last"]
                if a["camera"]==b["camera"] or not b["ingress"] or not -self.cfg["decision_s"]<=gap<=self.cfg["cross_gap_s"]:
                    continue
                tail, head = self.src.prefix(left,end)[-1], self.src.prefix(right,end)[0]
                if tail[1][5]!=head[1][5]:
                    continue
                va=descriptor(self.src.view(a["camera"],tail[0]),tail[1])
                vb=descriptor(self.src.view(b["camera"],head[0]),head[1])
                similarity=float(va@vb)
                edge={"from":left,"to":right,"gap_s":round(gap,3),"appearance":round(similarity,3),
                      "outgoing_shape":a["shape"],"incoming_shape":b["shape"],
                      "other_visible_movers":sum(key not in (left,right) and x["camera"] in (a["camera"],b["camera"])
                           and x["first"]<=max(a["last"],b["first"]) and x["last"]>=min(a["last"],b["first"])
                           for key,x in motion),
                      "possible":similarity>=self.cfg["appearance_floor"],"verified":False}
                hypotheses[left].append(edge)
                hypotheses[right].append(edge)
        return hypotheses

    def matching(self, key, against, end):
        item = self.catalog[key]
        path = self.src.prefix(key,end)
        return [other for other in against if other!=key and
                self.catalog[other]["camera"]==item["camera"] and
                same_camera_path(path,self.src.prefix(other,end))>=self.cfg["shared_boxes"]]

    def corrections(self, end, current, resolved):
        ledger = self.state["I"]
        undone = {r["parent"] for r in ledger if r["parent"] is not None}
        for old in list(ledger):
            key = old["candidate"]
            if old["parent"] is not None or key in undone or end<=old["t"]:
                continue
            matches = self.matching(key,current,end)
            witnesses = []
            for other in matches:
                row = resolved[other]
                prior = self.src.prefix(key,old["t"])
                before = (self.src.prefix(other,old["t"]) if self.catalog[other]["available"]<=old["t"] else [])
                if same_camera_path(prior,before)>=self.cfg["shared_boxes"]:
                    continue
                if old["delta"]<0:
                    additional = sum(t>old["track_last"] for t,_ in self.src.prefix(other,end))
                    if additional<2:
                        continue
                elif not any(r["candidate"]==other and r["delta"]>0 and r["parent"] is None
                             and other not in undone and r["t"]<=old["t"] for r in ledger):
                    continue
                witnesses.append((other,row["last"]))
            if len(witnesses)==1:
                other,pixel = witnesses[0]
                publish(ledger,key,end,-old["delta"],correction_kind(pixel,old["t"]),pixel,key,
                        witness_path=other, link_available=self.catalog[other]["available"])
                undone.add(key)

    def step(self,end):
        if end!=self.state["cursor"]+self.cfg["decision_s"]:
            raise ValueError("Observation packets must be consecutive")
        episodes=self.state["episodes"]
        for key in self.by_release[end]:
            item=self.catalog[key]
            episodes[key]={"first_release":end,"camera":item["camera"],"updates":[]}
        current = {}
        for key,stored in episodes.items():
            # Dense graph segments are immutable once released. Keep long-term evidence
            # but only recalculate behavior while the current review window is open.
            if not stored["updates"] or end-stored["first_release"]<=self.cfg["review_s"]:
                row=self.observe(self.catalog[key],end)
                if row:
                    stored["updates"].append(row)
                    current[key]=row
        recent={key:stored["updates"][-1] for key,stored in episodes.items()
                if stored["updates"] and end-stored["updates"][-1]["last"]<=
                self.cfg["cross_gap_s"]+self.cfg["review_s"]}
        hypotheses=self.handoffs(recent,end)
        blocked=[]
        for arm in ("G","H","I"):
            ledger=self.state[arm]
            published={r["candidate"] for r in ledger if r["parent"] is None}
            for key,row in current.items():
                if key in published or not row["action"]:
                    continue
                if self.matching(key,published,end):
                    continue
                options=[h for h in hypotheses[key] if h["possible"]]
                if arm!="G" and options:
                    if arm=="H":
                        blocked.append(key)
                    continue
                publish(ledger,key,end,row["action"],row["behavior"],row["evidence_s"],
                        track_last=row["last"])
                published.add(key)
        self.corrections(end,current,current)
        self.state["packets"].append({"t":end,"released":self.by_release[end],"blocked":blocked,
                                      "cross_hypotheses":[h for k,hs in hypotheses.items() for h in hs if h["from"]==k]})
        self.state["cursor"]=end
