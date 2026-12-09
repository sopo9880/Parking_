"""Boundary-evidence counter with a separately gated experimental correction."""
from dataclasses import dataclass, field
import json
from math import dist, hypot
import os
from pathlib import Path

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())


@dataclass(frozen=True)
class Event:
    tick: int
    gate: str
    direction: str
    episode: str
    evidence: str

    @property
    def key(self):
        return f"{self.gate}:{self.direction}:{self.episode}"


@dataclass
class Counter:
    initial: int
    entered: int=0
    left: int=0
    adjustment: int=0
    log: list=field(default_factory=list)
    seen: set=field(default_factory=set)
    last_correction_tick: int=-1

    def __post_init__(self):
        if type(self.initial) is not int or self.initial<0:
            raise ValueError("Initial occupancy must be a nonnegative integer")

    @property
    def current(self):
        return self.initial+self.entered-self.left+self.adjustment

    def ingest(self,event,verified):
        if event.direction not in ("IN","OUT"):
            raise ValueError("Incorrect crossing direction")
        if event.gate not in verified or event.evidence!="two_sided_crossing":
            why="UNVERIFIED_SCOPE"
        elif event.key in self.seen:
            why="DUPLICATE_EPISODE"
        elif event.direction=="OUT" and self.current==0:
            why="UNDERFLOW"
        else:
            why="ACCEPTED"
            self.seen.add(event.key)
            self.entered+=event.direction=="IN"
            self.left+=event.direction=="OUT"
        self.log.append({"tick":event.tick,"gate":event.gate,"direction":event.direction,"episode":event.episode,
                         "status":why,"count":self.current})
        return why

    def correct(self,tick,estimate,*,independent,scope_verified):
        if not independent or not scope_verified or type(estimate) is not int or estimate<0 or tick<=self.last_correction_tick:
            return False
        cap=RULE["correction"]["max_step_per_observation"]
        step=max(-cap,min(cap,estimate-self.current))
        self.adjustment+=step
        self.last_correction_tick=tick
        if step:
            self.log.append({"tick":tick,"direction":"CORRECTION","step":step,"count":self.current})
        return bool(step)

    def checkpoint(self,path):
        temp=path.with_name(path.name+".tmp")
        with temp.open("w",encoding="utf-8") as f:
            json.dump({"initial":self.initial,"entered":self.entered,"left":self.left,"adjustment":self.adjustment,
                "log":self.log,"seen":sorted(self.seen),"last_correction_tick":self.last_correction_tick},f)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)

    @classmethod
    def restore(cls,path):
        row=json.loads(path.read_bytes())
        row["seen"]=set(row["seen"])
        return cls(**row)


@dataclass(frozen=True)
class Gate:
    key: str
    start: tuple
    end: tuple

    def side(self,point):
        x,y=point
        a,b=self.start
        u,v=self.end
        length=hypot(u-a,v-b)
        if length==0:
            raise ValueError("Degenerate boundary")
        span=((x-a)*(u-a)+(y-b)*(v-b))/length**2
        signed=((u-a)*(y-b)-(v-b)*(x-a))/length
        if not 0<=span<=1 or abs(signed)<5:
            return 0
        return 1 if signed>0 else -1


def crossing(gate,points):
    # Both sides have independently observed samples. Missing or hovering points do not create opposite evidence.
    n=RULE["gate"]["stable_observations_each_side"]
    signs=[gate.side(p) for p in points]
    if len(signs)>=n*2 and len(set(signs[:n]))==1 and len(set(signs[-n:]))==1:
        if signs[0]*signs[-1]==-1:
            return "IN" if signs[-1]==1 else "OUT"
    return None


def foot(box):
    return ((box[0]+box[2])*.5,box[3])


def edge(point,margin):
    x,y=point
    distances=(x,y,480-x,270-y)
    i=min(range(4),key=distances.__getitem__)
    return ("left","top","right","bottom")[i] if distances[i]<=margin else None


class ShortTracker:
    """Local detection association only. No track is carried beyond four seconds."""
    def __init__(self,cam,gates=()):
        self.cam=cam
        self.gates=tuple(gates)
        self.live={}
        self.sequence=0
        self.peak=0

    def candidates(self,t,rows):
        policy=RULE["short_tracking"]
        obj=[(o["class"],o["box"],foot(o["box"])) for o in rows if o["class"] in (2,3,5,7)]
        proposals=[]
        links=[]
        triggered=[]
        for key,q in self.live.items():
            age=t-q["samples"][-1][0]
            if age>policy["max_missing_ticks"] or t-q["first"]>=policy["max_ticks"]:
                continue
            _,b,p=q["samples"][-1]
            radius=min(54,max(13,.63*(b[2]-b[0])))*age
            for j,(clazz,_,now) in enumerate(obj):
                if clazz==q["class"] and dist(now,p)<=radius:
                    links.append((dist(now,p)/radius,key,j))
        used_track=set()
        used_obj=set()
        for _,key,j in sorted(links):
            if key in used_track or j in used_obj:
                continue
            q=self.live[key]
            q["samples"].append((t,*obj[j][1:]))
            for gate in self.gates:
                direction=crossing(gate,[sample[2] for sample in q["samples"]])
                if direction and (gate.key,direction) not in q["emitted"]:
                    q["emitted"].add((gate.key,direction))
                    triggered.append(Event(t,gate.key,direction,f"{self.cam}:{q['first']}:{key}","two_sided_crossing"))
            used_track.add(key)
            used_obj.add(j)
        for key,q in list(self.live.items()):
            first,latest=q["first"],q["samples"][-1][0]
            if t-latest>policy["max_missing_ticks"] or t-first>=policy["max_ticks"]:
                if t-latest>policy["max_missing_ticks"]:
                    p=self.end_candidate(q,"OUT")
                    if p:
                        proposals.append(p)
                self.live.pop(key)
            elif len(q["samples"])==policy["min_tape_observations"] and not q["entry_noted"]:
                q["entry_noted"]=True
                p=self.end_candidate(q,"IN")
                if p:
                    proposals.append(p)
        for j,(clazz,box,point) in enumerate(obj):
            if j not in used_obj:
                self.sequence+=1
                self.live[self.sequence]={"class":clazz,"samples":[(t,box,point)],"first":t,"entry_noted":False,"emitted":set()}
        self.peak=max(self.peak,len(self.live))
        return proposals,triggered

    def end_candidate(self,q,direction):
        samples=q["samples"]
        if len(samples)<RULE["short_tracking"]["min_tape_observations"]:
            return None
        first,last=samples[0],samples[-1]
        which=first if direction=="IN" else last
        bit=edge(which[2],RULE["short_tracking"]["edge_pixels"])
        other=last if direction=="IN" else first
        if bit and edge(other[2],RULE["short_tracking"]["edge_pixels"])!=bit and dist(first[2],last[2])>=RULE["short_tracking"]["movement_pixels"]:
            return {"tick":which[0],"camera":self.cam,"proposal":direction,"edge":bit,"status":"FOV_ONLY",
                    "span_ticks":last[0]-first[0],"start_box":first[1],"end_box":last[1],"other_tick":other[0]}
        return None
