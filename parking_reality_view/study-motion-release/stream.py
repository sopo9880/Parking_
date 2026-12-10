"""Incremental presentation of existing detector graph edges."""
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

from core import assignment
from source import center, close_at, same_camera_path, width
from adjudicate import directional


@dataclass
class Chain:
    last: tuple
    lead: list
    path: list = field(default_factory=list)
    moving: list = field(default_factory=list)
    episode: str | None = None


def moving(before, after):
    t,a=before
    s,b=after
    displacement=np.linalg.norm(center(b)-center(a))
    scale=max(15.,b[2]-b[0])
    return displacement>=max(3.,.065*scale) and displacement/(s-t)>=.20*scale


def has_segment(path, moving_times):
    if len(moving_times)<3:
        return False
    centers=np.array([center(row) for _,row in path])
    return np.linalg.norm(np.ptp(centers,axis=0))>=max(13.,.34*np.median([width(r) for _,r in path]))


class CameraStream:
    def __init__(self, camera, fps, frames, edges, config):
        self.camera,self.fps,self.frames,self.edges,self.config=camera,fps,frames,edges,config
        self.index=0
        self.at={}
        self.episodes={}
        self.direction_schedule=[]
        self.edges_count=0

    def advance(self,end):
        while self.index<len(self.frames) and self.frames[self.index].t<=end:
            current=self.frames[self.index]
            links=assignment([(a,b,score-.34) for a,b,_,score in self.edges[self.index]
                              if a in self.at and score>.34])
            candidates=defaultdict(list)
            targets_for=defaultdict(list)
            for a,b,_,strength in self.edges[self.index]:
                if a in self.at and strength>.34:
                    candidates[b].append(a)
                    targets_for[a].append(b)
            targets={b:(self.at.pop(a),len(candidates[b]),len(targets_for[a])) for a,b in links}
            self.edges_count+=len(links)
            for node,row in zip(current.ids,current.boxes):
                point=(current.t,row.tolist())
                if node not in targets:
                    self.at[node]=Chain(point,[point])
                    continue
                chain, competitors, branches=targets[node]
                self.follow(chain,point,competitors,branches)
                chain.last=point
                self.at[node]=chain
            self.at={key:c for key,c in self.at.items()
                     if current.t-c.last[0]<self.config["max_gap_s"]}
            self.index+=1

    def follow(self,chain,point,competing_sources,competing_destinations):
        now=point[0]
        qualifies=moving(chain.last,point)
        if not chain.moving or now-chain.moving[-1]>3.:
            chain.moving=[]
            chain.path=[]
            chain.episode=None
        if qualifies:
            if not chain.moving:
                chain.path=[r for r in chain.lead if chain.last[0]-r[0]<=1.
                            and np.linalg.norm(center(r[1])-center(chain.last[1]))<=.12*width(chain.last[1])]
            chain.moving.append(now)
        if chain.moving and (qualifies or (now-chain.moving[-1]<=2. and
            np.linalg.norm(center(point[1])-center(chain.path[-1][1]))<=.12*width(point[1]))):
            chain.path.append(point)

        if chain.moving and (chain.episode or has_segment(chain.path,chain.moving)):
            if chain.episode is None:
                chain.episode=f"P{self.fps}:{self.camera}:{len(self.episodes)}"
                self.episodes[chain.episode]={"camera":self.camera,"fps":self.fps,"released":now,
                   "first_detection":chain.path[0][0],"first_motion":chain.moving[0],
                   "last_link":now,"path":[],"first_direction":{}}
            event=self.episodes[chain.episode]
            path=chain.path
            displacements=[center(b)-center(a) for (_,a),(_,b) in zip(path,path[1:])]
            event.update(last_detection=now, competing_sources=competing_sources,
                         competing_destinations=competing_destinations,
                         observed_pixel_path_length=round(sum(float(np.linalg.norm(x)) for x in displacements),2),
                         direction_xy=(center(path[-1][1])-center(path[0][1])).tolist(),
                         had_stationary_prefix=path[0][0]<chain.moving[0] and any(
                             not moving(a,b) for a,b in zip(path,path[1:]) if b[0]<chain.moving[0]))
            if len(event["path"])!=len(chain.path):
                event.update(path=chain.path.copy(),last_link=now)
                for delta in (1,-1):
                    if directional(chain.path,delta):
                        event["first_direction"].setdefault(str(delta),now)
                        self.direction_schedule.append({"event":chain.episode,"delta":delta,
                            "delivered":now,"pixel":chain.path[0 if delta>0 else -1][0]})
        chain.lead=[r for r in chain.lead if now-r[0]<=1.]+[point]

    def current_status(self, event, end):
        # An open association cannot be supplied as a terminated path to frozen K.
        return "CONTINUED" if end-event["last_detection"]<self.config["max_gap_s"] else "LOST"


def align(provisional, confirmed, minimum):
    """Only a unique same-view overlap admits validation, never bridge cameras."""
    matches=[]
    for key,event in provisional.items():
        if event["camera"]!=confirmed["camera"]:
            continue
        path=event["path"]
        n=same_camera_path(path,confirmed["path"])
        if n>=minimum:
            common=set(t for t,_ in path)&set(t for t,_ in confirmed["path"])
            matches.append((key,n,len(common)-n))
    return matches


def reconcile(path, confirmed, contradictions):
    if not contradictions:
        return path
    start,finish=confirmed[0][0],confirmed[-1][0]
    # Discard the unvalidated provisional tail if its continuity has been contradicted.
    return [r for r in path if r[0]<start]+[r for r in confirmed if r[0]<=finish]
