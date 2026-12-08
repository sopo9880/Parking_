"""Past-only, journaled functional map with frozen stable anchors."""
from collections import Counter,defaultdict
from dataclasses import dataclass,field
import json
from pathlib import Path
from time import perf_counter

import numpy as np

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
W,H=480,270
CELL=RULE["learning"]["route_grid_px"]
ACTIVE={"SUPPORTED","STABLE"}


def anchor(box):
    a,b,c,d=box
    return np.array([(a+c)/2,d])


def size(box):
    a,b,c,d=box
    return float(max(12,np.sqrt(max((c-a)*(d-b),0))))


@dataclass
class Element:
    ident: str
    kind: str
    center: list
    geometry: list
    first: int
    last: int
    state: str="CANDIDATE"
    confidence: float=.22
    count: int=0
    deviation: float=0.
    episodes: set=field(default_factory=set)
    time_bins: set=field(default_factory=set)
    evidence: set=field(default_factory=set)
    locations: list=field(default_factory=list)
    members: list=field(default_factory=list)

    def view(self):
        return {"id":self.ident,"type":self.kind,"center":self.center,"geometry":self.geometry,"first":self.first,
                "last":self.last,"state":self.state,"confidence":round(self.confidence,3),"observations":self.count,
                "distinct_evidence_events":len(self.episodes),"time_bins":len(self.time_bins),
                "uncertainty_px":round(self.deviation,3),"evidence":sorted(self.evidence),"members":self.members}


class MapLearner:
    def __init__(self):
        self.items={}
        self.index={}
        self.visits={}
        self.motion={}
        self.journal=[]
        self.version=0
        self.last=-1
        self.first_usable=None
        self.update_ms=[]

    def edit(self,element,next_state,t,why):
        if element.state==next_state and why!="created":
            return
        self.version+=1
        self.journal.append({"version":self.version,"tick":t,"id":element.ident,"from":None if why=="created" else element.state,
                             "to":next_state,"reason":why,"center":list(element.center),"evidence_events":len(element.episodes)})
        element.state=next_state

    def known(self,key,kind,point,geometry,t,members=None):
        found=self.index.get(key)
        if found:
            return self.items[found]
        ident=f"{kind}-{len(self.items)+1:04}"
        element=Element(ident,kind,list(point),list(geometry),t,t,members=list(members or []))
        self.items[ident]=element
        self.index[key]=ident
        self.edit(element,"CANDIDATE",t,"created")
        return element

    def witness(self,e,t,event,where,source,stationary_long=False):
        e.count+=1
        e.last=t
        e.episodes.add(str(event))
        e.time_bins.add(t//60)
        e.evidence.add(source)
        if not e.locations or t%10==0:
            e.locations.append(list(where))
            e.locations=e.locations[-50:]
        cloud=np.asarray(e.locations)
        center=np.median(cloud,axis=0)
        e.deviation=float(np.median(np.linalg.norm(cloud-center,axis=1)))
        if e.state not in ("STABLE","RETIRED"):
            step=np.clip(center-e.center,-1.,1.)
            e.center=(np.asarray(e.center)+step).tolist()
        if e.kind in ("LINE","VISIBLE_FLOOR","OCCLUSION"):
            support=len(e.episodes)>=3 and len(e.time_bins)>=2
            strong=support and len(e.episodes)>=6 and len(e.time_bins)>=3 and e.deviation<=3.5
        else:
            support=len(e.episodes)>=RULE["learning"]["min_distinct_tracks"]
            strong=support and len(e.episodes)>=RULE["learning"]["min_stable_tracks"] and len(e.time_bins)>=2 and e.deviation<=4
        e.confidence=min(.96,.22+.18*support+.26*strong+.04*min(5,len(e.episodes))+.03*stationary_long)
        if e.state=="RETIRED":
            return
        if strong:
            self.edit(e,"STABLE",t,"independent evidence and stable anchor")
        elif support:
            self.edit(e,"SUPPORTED",t,"repeated evidence")
        elif e.state=="UNKNOWN":
            self.edit(e,"CANDIDATE",t,"observed again")

    def observe_station(self,key,t,box,pt,park):
        previous=self.visits.get(key)
        width=size(box)
        if not park:
            self.visits.pop(key,None)
            return
        if previous and t-previous[1]<=3 and np.linalg.norm(pt-previous[2])<=max(4.,.16*width):
            previous[1]=t
            previous[2]=pt
        else:
            previous=[t,t,pt,None]
            self.visits[key]=previous
        age=t-previous[0]+1
        if age<RULE["learning"]["parking_min_observation_ticks"]:
            return
        xy=(int(pt[0]//CELL),int(pt[1]//CELL))
        neighbors=[(float(np.linalg.norm(pt-e.center)),e) for e in self.items.values()
                   if e.kind=="PARK" and e.state!="RETIRED" and np.linalg.norm(pt-e.center)<=max(9,.38*width)]
        if neighbors:
            _,element=min(neighbors,key=lambda x:x[0])
        else:
            element=self.known(("PARK",*xy),"PARK",pt.tolist(),box,t)
            if element.state=="RETIRED":
                self.index.pop(("PARK",*xy))
                element=self.known(("PARK",*xy),"PARK",pt.tolist(),box,t)
        previous[3]=element.ident
        nearby=[n for n in self.items.values() if n.kind=="ROUTE" and n.state in ACTIVE and
                np.linalg.norm(np.asarray(n.center)-pt)<CELL*.54]
        if nearby and len(element.episodes)<=1 and age<RULE["learning"]["park_stable_visit_ticks"]:
            self.witness(element,t,key,pt.tolist(),"short dwell at repeated route")
            self.edit(element,"CONFLICTED",t,"short dwell overlaps active route")
            return
        if element.state=="CONFLICTED":
            self.edit(element,"CANDIDATE",t,"sustained or separate observation")
        # Long duration can preserve a candidate, but never counts as a separate event.
        self.witness(element,t,key,pt.tolist(),"detector-linked stationary episode",age>=RULE["learning"]["park_stable_visit_ticks"])

    def observe_motion(self,key,t,box,pt):
        previous=self.motion.get(key)
        self.motion[key]=(t,pt)
        if not previous or t-previous[0]>3:
            return False
        displacement=float(np.linalg.norm(pt-previous[1]))
        if not max(1.3,.037*size(box))<=displacement<=max(32,.75*size(box)):
            return False
        p=tuple(np.clip(np.asarray(previous[1])//CELL,[0,0],[19,11]).astype(int).tolist())
        q=tuple(np.clip(np.asarray(pt)//CELL,[0,0],[19,11]).astype(int).tolist())
        points=[([int(x*CELL+CELL/2),min(H-3,int(y*CELL+CELL/2))],(x,y)) for x,y in (p,q)]
        linked=[]
        for center,cell in points:
            node=self.known(("ROUTE",*cell),"ROUTE",center,[],t)
            self.witness(node,t,key,center,"bounded displacement in image")
            linked.append(node)
        if p!=q:
            x,y=linked
            loc=np.mean([x.center,y.center],axis=0).tolist()
            edge=self.known(("LINK",p,q),"LINK",loc,[],t,[x.ident,y.ident])
            self.witness(edge,t,key,loc,"directed consecutive observations")
        if min(pt[0],W-pt[0],pt[1],H-pt[1])<13:
            b=int(np.argmin([pt[0],W-pt[0],pt[1],H-pt[1]]))
            if np.linalg.norm(previous[1]-[W/2,H/2])<np.linalg.norm(pt-[W/2,H/2]):
                border=self.known(("BORDER",b,*q),"BORDER",pt.tolist(),[],t)
                self.witness(border,t,key,pt.tolist(),"outward image observation")
        return True

    def step(self,t,record,visual):
        if t<=self.last:
            raise ValueError("Map input timestamp must increase")
        self.last=t
        start=perf_counter()
        for box in record["input"]:
            if box["class"] not in (2,3,5,7) or box["confidence"]<.33:
                continue
            key=box["id"]
            b=box["box"]
            p=anchor(b).clip([0,0],[W-1,H-1])
            moving=self.observe_motion(key,t,b,p)
            self.observe_station(key,t,b,p,not moving)
        if t%30==0:
            for kind,pos,geom in visual:
                q=tuple(int(z//16) for z in pos)
                if kind=="LINE":
                    theta=np.degrees(np.arctan2(geom[3]-geom[1],geom[2]-geom[0]))%180
                    q+=tuple([int(theta//20)])
                e=self.known((kind,*q),kind,pos,geom,t)
                self.witness(e,t,t//30,pos,"visible unmasked image sample")
            for e in self.items.values():
                if e.state in ("CANDIDATE","CONFLICTED") and t-e.last>420:
                    self.edit(e,"UNKNOWN",t,"untested for 210 seconds")
                if e.state=="UNKNOWN" and t-e.last>720:
                    self.edit(e,"RETIRED",t,"weak no-corroboration candidate expired")
            if self.first_usable is None:
                states=Counter(x.kind for x in self.items.values() if x.state in ACTIVE)
                if states["PARK"]>=2 and states["LINK"]>=1:
                    self.first_usable=t
        self.update_ms.append((perf_counter()-start)*1000)

    def snapshot(self):
        return {"tick":self.last,"version":self.version,"first_usable":self.first_usable,
                "elements":[e.view() for e in self.items.values()]}

    def graph(self):
        lineage={n.ident:i for i,n in enumerate(self.items.values()) if n.kind=="ROUTE" and n.state in ACTIVE}
        slots=[{"id":i,"center":e.center,"vehicle_bbox_proxy":e.geometry}
               for i,e in enumerate(self.items.values()) if e.kind=="PARK" and e.state in ACTIVE]
        return {"slots":slots,"lane_nodes":[{"id":ident,"center":self.items[key].center} for key,ident in lineage.items()]}
