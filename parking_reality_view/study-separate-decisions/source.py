"""Load sealed causal sources and accumulate every frame into five-second packets."""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-local-sequential"))
from packet_engine import CAMS, read, save, digest, witness, normalized, center, width, descriptor, appearance, iou

CLOCK=list(range(0,1231,5))


def close_at(t):
    return int(np.ceil(t/5)*5)


def rec(t,row):
    return {"t":t,"box":row}


class Source:
    def __init__(self,root):
        archive=root/"aisle"
        frozen=read(archive/"integration"/"field-seal.json")["frozen_input_files"]
        self.fingerprint={k:digest(archive/k) for k in ("gray.npy","detections.jsonl","capture.json")}
        if self.fingerprint!={k:frozen[k] for k in self.fingerprint}:
            raise ValueError("Detector archive differs from its seal")
        self.rows={tick/10:boxes for tick,boxes in (json.loads(line) for line in
                                      (archive/"detections.jsonl").read_text(encoding="utf-8").splitlines())}
        self.index={t:i for i,t in enumerate(self.rows)}
        self.gray=np.load(archive/"gray.npy",mmap_mode="r")
        if len(self.rows)!=len(self.gray) or len(self.rows)!=7381:
            raise ValueError("Incomplete detector archive")
        old=root/"causal-auto"/"2fps"
        ledger=old/"replay.json"
        identity=digest(ledger)
        if identity!=read(old/"seal.json")["replay_sha256"]:
            raise ValueError("The archived 52 proposals changed")
        pre=root/"causal-link-stage2-package"/"features-local.json"
        own=read(pre)
        if own["metrics"]["baseline_id"]!=identity or own["metrics"]["cache_id"]!=self.fingerprint["detections.jsonl"]:
            raise ValueError("The reconstructed local paths use another source")
        old_state=read(ledger)["manager"]
        self.old=old_state["ledger"]
        if len(self.old)!=52 or any(r["reversed_s"] is not None for r in self.old):
            raise ValueError("Wrong saved baseline release")
        self.candidates={}
        self.paths={}
        for r in self.old:
            k=f"A-{r['id']:03d}"
            camera=r["camera"]
            track=f"{camera}:{r['local_track']}"
            self.candidates[k]={"id":k,"source":"ARCHIVED_C","t":close_at(r["t"]),
                "seen":r["observed_s"],"source_t":r["t"],"sign":r["delta"],"camera":camera,"path_id":track}
            self.paths[track]=own["paths"][track]
        result=root/"temporal-field"/"inference.json"
        graph=read(result)
        if digest(result)!=read(result.with_name("inference-seal.json"))["sha256"]:
            raise ValueError("Dense path archive failed seal")
        self.fingerprint.update({"archived_auto":identity,"recovered_paths":digest(pre),
                                 "dense_graph":digest(result)})
        self.graphs={fps:graph["fps"][str(fps)]["modes"]["temporal"]["tracks"] for fps in (2,5)}
        self.graph_catalog={2:[],5:[]}
        self.parking=[]
        for fps,traces in self.graphs.items():
            for k,track in enumerate(traces):
                if track["available_s"]>1230:
                    continue
                name=f"{fps}:{k}"
                path=track["path"]
                self.paths[name]=path
                at=close_at(track["available_s"])
                first,last=path[0][0],path[-1][0]
                if track["reason"]=="STILL":
                    self.parking.append({"path_id":name,"camera":track["camera"],"at":at,"last":last})
                # Leave unclassified local movement visible as an incident without a signed proposal.
                for sign,part,seen in ((1,path[:5],first),(-1,path[-5:],last)):
                    if sign<0 and track["reason"]!="LOST":
                        continue
                    if witness([rec(t,x) for t,x in part],sign>0):
                        label=f"G{fps}-{k:03d}-{sign:+d}"
                        self.candidates[label]={"id":label,"source":f"GRAPH_{fps}","t":at,
                          "seen":seen,"source_t":track["available_s"],"sign":sign,
                          "camera":track["camera"],"path_id":name}
                        self.graph_catalog[fps].append(label)

    def view(self,camera,t):
        return self.gray[self.index[t],CAMS.index(camera)]

    def observations(self,camera,t):
        return self.rows[t][CAMS.index(camera)]

    def packets(self,fps):
        previous=None
        output={t:{cam:{"frames":0,"detected_frames":0,"active_frames":0,"exposure_changes":0}
                   for cam in CAMS} for t in CLOCK}
        for t in self.rows:
            if round(t*10)%(10//fps):
                continue
            current=output[close_at(t)]
            for cam in CAMS:
                stats=current[cam]
                stats["frames"]+=1
                stats["detected_frames"]+=bool(self.observations(cam,t))
                if previous is None:
                    continue
                a=self.view(cam,previous)
                b=self.view(cam,t)
                difference=b.astype(np.int16)-a
                background=int(np.median(difference))
                if abs(background)>19:
                    stats["exposure_changes"]+=1
                    continue
                mask=np.uint8(np.abs(difference-background)>17)
                clean=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
                n, _, regions, _=cv.connectedComponentsWithStats(clean)
                if any(20<=r[cv.CC_STAT_AREA]<=2300 for r in regions[1:n]):
                    stats["active_frames"]+=1
            previous=t
        if sum(pack[CAMS[0]]["frames"] for pack in output.values())!=1230*fps+1:
            raise ValueError("Dense observation frames are missing")
        return output

    def prefix(self,key,end):
        return [r for r in self.paths[key] if r[0]<=end]

    def historical_box(self,cam,t,row,sim=.64):
        image=self.view(cam,t)
        basis=descriptor(image,row)
        viable=[[normalized(row,x),x] for x in self.observations(cam,t)
                if normalized(row,x)<=.12 and iou(np.asarray(row[:4]),np.asarray(x[:4]))>=.55]
        if not viable or np.linalg.norm(basis)<.25:
            return None
        return min(viable,key=lambda x:x[0])[1]

    def parked_before(self,cam,t,box):
        begin=max(0,t-6)
        witness=[]
        current=np.asarray(descriptor(self.view(cam,t),box))
        for q in np.arange(begin,t-.49,.5):
            q=float(q)
            if q not in self.rows:
                continue
            row=self.historical_box(cam,q,box)
            if row is None or appearance(current,descriptor(self.view(cam,q),row))<.66:
                continue
            witness.append(q)
        return witness

    def initial_chain(self,cam,witness,box):
        """Only contiguous raw observations can support an initial-presence claim."""
        if len(witness)<2 or witness[-1]-witness[0]<1.:
            return False
        anchor=descriptor(self.view(cam,witness[0]),box)
        for i in range(int(round(witness[0]*2))+1):
            t=i/2
            candidate=self.historical_box(cam,t,box)
            if candidate is None or appearance(anchor,descriptor(self.view(cam,t),candidate))<.61:
                return False
        return True


def same_camera_path(one,two):
    """Verify shared detector boxes, not timing alone."""
    indexed={t:row for t,row in one}
    return sum(t in indexed and iou(np.asarray(row[:4]),np.asarray(indexed[t][:4]))>=.66
                    and row[5]==indexed[t][5] for t,row in two)


def descriptor_distance(src,cam,old,new):
    a=descriptor(src.view(cam,old[0]),old[1])
    b=descriptor(src.view(cam,new[0]),new[1])
    return appearance(a,b)
