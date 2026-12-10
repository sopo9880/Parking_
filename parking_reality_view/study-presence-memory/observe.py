"""Observe existing selected links without changing their assignment."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"study-motion-release"))
from run import CounterFeed, CameraStream
from source import CAMS, close_at, same_camera_path
from core import frame_features, make_edges
from stream import moving


class EvidenceStream(CameraStream):
    def __init__(self,*args):
        super().__init__(*args)
        self.chains={}
        self.associations={}
        self.origins={}

    def follow(self,chain,point,competing_sources,competing_destinations):
        key=id(chain)
        if key not in self.chains:
            # Hold the object reference so Python cannot recycle an identity.
            self.chains[key]=(str(len(self.chains)),chain)
            token=self.chains[key][0]
            self.origins[token]=[{"t":chain.last[0],"stationary":None,"competing":False}]
        token=self.chains[key][0]
        previous=chain.last
        self.origins[token].append({"t":point[0],"stationary":not moving(previous,point),
                                    "competing":competing_sources>1 or competing_destinations>1})
        super().follow(chain,point,competing_sources,competing_destinations)
        if chain.episode:
            self.associations[chain.episode]=token

    def evidence(self,event,at):
        token=self.associations.get(event)
        if token is None:
            return None,None
        row=self.episodes[event]
        first=row["first_motion"]
        previous=[r for r in self.origins[token] if r["t"]<first]
        # Only the prefix before the current motion start is used for its origin.
        # Two seconds of directly linked, unambiguous stationary observations.
        tail=[]
        for r in reversed(previous):
            if r["stationary"] is False or r["competing"]:
                break
            tail.append(r["t"])
        direction_evidence=row["first_direction"]
        initial=previous and previous[0]["t"]==0 and not any(r["competing"] for r in previous)
        origin={"camera":self.camera,"chain":f"{self.camera}:{token}",
                "first_detection":self.origins[token][0]["t"],"before_motion_stationary_s":
                round(first-min(tail),3) if tail else 0.,"initial_chain":bool(initial),
                "earlier_direction":dict(direction_evidence),"last_detection":row["last_detection"],
                "episode_first":row["first_detection"],"motion_first":first}
        return origin,self.origins[token]


def build(src,end,cfg):
    rows=[(t,src.index[t],boxes) for t,boxes in src.rows.items() if t<=end and round(t*10)%2==0]
    streams={}
    for k,cam in enumerate(CAMS):
        frames=frame_features(rows,src.gray,k,5)
        edges,_=make_edges(frames,src.gray,k,5,cfg)
        streams[cam]=EvidenceStream(cam,5,frames,edges,cfg)
    return streams


def mature_paths(src,end):
    for n,track in enumerate(src.graphs[5]):
        if track["available_s"]<=end:
            yield close_at(track["available_s"]),f"5:{n}",track


def shared(a,b):
    return same_camera_path(a,b)>=2
