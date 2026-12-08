"""Sequential image evidence and comparative lifecycle replays for study 84."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from audit81 import bind
from frames82 import VIEWS,save
from observe83 import load,stream,put
from learner84 import MapLearner,RULE,W,H
from score82 import count_stats


def rectangle(box):
    a,b,c,d=np.rint(box).astype(int).tolist()
    return max(a,0),max(b,0),min(c,W),min(d,H)


class Evidence:
    def __init__(self):
        self.background=np.zeros((H,W),np.float32)
        self.hits=np.zeros((H,W),np.uint16)
        self.unstable=np.zeros((H,W),np.uint16)
        self.last=None
        self.gray=None
        self.cover=np.zeros((H,W),bool)
        self.glare=np.zeros((H,W),bool)
        self.original=None
        self.detector=cv.createLineSegmentDetector()

    def begin(self,image,boxes):
        self.original=image
        self.gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        self.cover.fill(False)
        for r in boxes:
            a,b,c,d=rectangle(r["box"])
            self.cover[b:d,a:c]=True
        c=cv.cvtColor(image,cv.COLOR_BGR2HSV)
        self.glare=(c[:,:,2]>=236)&(c[:,:,1]<50)

    def clear_score(self,box,last_patch):
        a,b,c,d=rectangle(box)
        if c-a<17 or d-b<10:
            return None
        valid=(self.hits[b:d,a:c]>=8)&~self.cover[b:d,a:c]&~self.glare[b:d,a:c]
        if valid.mean()<.87 or self.cover[b:d,a:c].mean()>.10:
            return None
        current=self.gray[b:d,a:c].astype(np.float32)
        reference=self.background[b:d,a:c]
        background_dist=float(np.mean(np.abs(current[valid]-reference[valid])))
        if last_patch is None or last_patch.shape!=current.shape:
            return None
        old_dist=float(np.mean(np.abs(last_patch[valid]-reference[valid])))
        if background_dist<11 and old_dist>=21 and old_dist-background_dist>=13:
            return {"empty_reference_MAE":background_dist,"prior_vehicle_reference_MAE":old_dist,
                    "usable_fraction":float(valid.mean())}
        return None

    def sample(self,record,t):
        sightings=[]
        if t%30:
            return sightings
        observed=(self.hits>=2)&~self.cover&~self.glare
        delta=np.abs(self.gray-self.background)
        persistent=observed&(delta<13)
        for y in range(30,H,32):
            for x in range(0,W,32):
                a=(slice(y,min(H,y+32)),slice(x,min(W,x+32)))
                if persistent[a].mean()>.69 and y>=.55*H:
                    sightings.append(("VISIBLE_FLOOR",[x+14,min(H-2,y+14)],[x,y,min(W,x+32),min(H,y+32)]))
                elif self.unstable[a].mean()>=3 and (self.cover[a]|self.glare[a]).mean()>.40:
                    sightings.append(("OCCLUSION",[x+14,min(H-2,y+14)],[x,y,min(W,x+32),min(H,y+32)]))
        lines=self.detector.detect(self.gray)[0]
        ridge=cv.subtract(self.gray,cv.GaussianBlur(self.gray,(0,0),3))
        if lines is not None:
            for a,b,c,d in sorted(lines.reshape(-1,4),key=lambda q:-np.linalg.norm(q[:2]-q[2:]))[:75]:
                if np.hypot(c-a,d-b)<22 or (b+d)/2<.31*H:
                    continue
                x,y=np.rint(np.linspace([a,b],[c,d],12)).astype(int).T
                x=np.clip(x,0,W-1)
                y=np.clip(y,0,H-1)
                if np.mean(persistent[y,x] & (ridge[y,x]>=8))>=.5:
                    sightings.append(("LINE",[float((a+c)/2),float((b+d)/2)],[float(z) for z in (a,b,c,d)]))
        return sightings

    def finish(self):
        visible=~(self.cover|self.glare)
        self.unstable[~visible]+=1
        self.unstable[visible]=np.maximum(self.unstable[visible].astype(np.int32)-1,0)
        first=visible&(self.hits==0)
        update=visible&~first
        self.background[first]=self.gray[first]
        self.background[update]=.96*self.background[update]+.04*self.gray[update]
        self.hits[visible]+=1


def make_aided(Lifecycle):
    class Aided(Lifecycle):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.image_evidence=None
            self.reference={}
            self.clean_streak={}
            self.clearances=[]

        def observe(self,v,r,t,recovered):
            super().observe(v,r,t,recovered)
            self.clean_streak.pop(v.key,None)
            if self.image_evidence is not None:
                a,b,c,d=rectangle(v.box)
                self.reference[v.key]=self.image_evidence.gray[b:d,a:c].copy()

        def lost(self,v,rows,t,glare,current_slot):
            if v.motion=="PARKED" and self.image_evidence is not None:
                measurement=self.image_evidence.clear_score(v.box,self.reference.get(v.key))
                if measurement:
                    before=self.clean_streak.get(v.key)
                    n=before[1]+1 if before and before[0]==t-1 else 1
                    self.clean_streak[v.key]=(t,n)
                    if n>=RULE["appearance_clear"]["min_consecutive_clear_ticks"]:
                        if v.state!="UNKNOWN" or v.reason!="VISIBLE_CLEAR_AT_LAST_OBSERVED_REGION":
                            self.clearances.append({"tick":t,"id":v.key,"last":v.last,"box":v.box,**measurement})
                        self.transition(v,"UNKNOWN",t,"VISIBLE_CLEAR_AT_LAST_OBSERVED_REGION")
                        return False
                else:
                    self.clean_streak.pop(v.key,None)
            return super().lost(v,rows,t,glare,current_slot)
    return Aided


def run_one(a,tile,Lifecycle):
    t0=perf_counter()
    r83=a.r83
    observations=list(stream(r83/"observations"/f"{tile}.jsonl"))
    original_graph=load(a.r81/"lifecycle"/tile/"graph.json")
    with np.load(a.r81/"lifecycle"/tile/"structure.npz") as raw:
        original_mask=raw["structure"].copy()
    baseline=list(stream(r83/"evaluation-final"/f"{tile}.jsonl"))
    video=cv.VideoCapture(str(r83/"reality-view"/tile/"cctv.mp4"))
    stage=a.out/tile
    stage.mkdir()
    color=Evidence()
    learner=MapLearner()
    Shadow=make_aided(Lifecycle)
    aide=Shadow("F_RAW",original_graph,original_mask)
    aide.image_evidence=color
    online={k:Lifecycle("F_RAW") for k,v in RULE["initial_prefix_ticks"].items() if k!="G_offline"}
    register=RULE["initial_prefix_ticks"]
    warm_results={}
    checkpoint={}
    all_counts={}
    graph={}
    first_applied={}
    renders=[]
    perf=[]
    known_colors={}
    with (stage/"operational.jsonl").open("w",encoding="utf-8") as out:
        for obs,base in zip(observations,baseline,strict=True):
            tick=obs["frame"]
            ok,image=video.read()
            if not ok:
                raise IOError("Timeline video ended before tracking input")
            start=perf_counter()
            color.begin(image,obs["direct"])
            visual=color.sample(obs,tick)
            if tick%30==0:
                graph=learner.graph()  # install only evidence through tick-1
            for key,engine in online.items():
                if tick>=register[key] and (tick%30==0 or tick==register[key]):
                    engine.graph=graph
                    if key not in first_applied:
                        first_applied[key]=perf_counter()-t0
                if tick+1==register[key]:
                    warm_results[key]={"initial_end_tick":tick,"wall_s_to_prefix":perf_counter()-t0,
                                       "processing_ms_total":sum(learner.update_ms)}
            outcome={key:engine.step(tick,obs["input"],obs["glare"]) for key,engine in online.items()}
            aided=aide.step(tick,obs["input"],obs["glare"])
            # Trigger a map update after the tick was processed, and only for future tracking ticks.
            learner.step(tick,obs,visual)
            color.finish()
            real_original=obs["C"]
            baseline_counts={"A_R82":(len(real_original["observed"]),len(real_original["estimated"])),
                "B_R83_fixed":(len(base["D"]["observed"]),len(base["D"]["estimated"])),
                "C_progressive":(len(outcome["E_300s"]["observed"]),len(outcome["E_300s"]["estimated"])),
                "D_visual_aux":(len(aided["observed"]),len(aided["estimated"])),
                "E_map_display_only":(len(real_original["observed"]),len(real_original["estimated"]))}
            all_counts[tick]={"methods":baseline_counts,"direct":len(obs["direct"]),
                 "prefix":{k:(len(x["observed"]),len(x["estimated"])) for k,x in outcome.items()}}
            colors={r["id"]:r["rgb"] for r in obs["input"]}
            replay={}
            for key,objects in (("A",real_original),("C",outcome["E_300s"]),("D",aided)):
                by_group={}
                for group,items in objects.items():
                    by_group[group]=[]
                    for obj in items:
                        palette_key=(key,obj["id"])
                        if group=="observed":
                            known_colors[palette_key]=colors.get(obj["source"])
                        by_group[group].append({**obj,"rgb":known_colors.get(palette_key)})
                replay[key]=by_group
            put(out,{"frame":tick,"version":learner.version,"modes":replay,"counts":baseline_counts,"direct":len(obs["direct"])})
            if tick in RULE["checkpoints_ticks"] or tick%60==0:
                sample=learner.snapshot()
                renders.append(sample)
                if tick in RULE["checkpoints_ticks"]:
                    checkpoint[str(tick)]=sample
                    save(stage/f"map-{tick:04}.json",sample)
            for key,value in register.items():
                if tick+1==value:
                    x=learner.snapshot()
                    save(stage/f"initial-{key}.json",x)
                    if key in warm_results:
                        warm_results[key]["elements"]=dict(Counter(v["type"]+"_"+v["state"] for v in x["elements"]))
            perf.append((perf_counter()-start)*1000)
    video.release()
    if len(all_counts)!=2461:
        raise RuntimeError("Expected 2461 source samples")
    save(stage/"journal.json",learner.journal)
    save(stage/"checkpoints.json",renders)
    save(stage/"visibility-clearances.json",aide.clearances)
    save(stage/"count-stream.json",all_counts)
    ops=load(r83/"evaluation-final"/f"{tile}-historical.json")["counts"]
    window=[r for r in ops if any(lo<=r["frame"]<hi for lo,hi in RULE["common_evaluation_windows_ticks"])]
    truth=[r["truth"] for r in window]
    def compared(pairs):
        return {"current":count_stats([x[0] for x in pairs],truth),"total":count_stats([sum(x) for x in pairs],truth)}
    totals={k:compared([all_counts[x["frame"]]["methods"][k] for x in window]) for k in baseline_counts}
    prefixes={k:compared([all_counts[x["frame"]]["prefix"][k] for x in window]) for k in online}
    diffs=[]
    for r in ops:
        t=r["frame"]
        a82=r["C_total"];fixed83=r["D_total"]
        if a82!=fixed83:
            diffs.append({"frame":t,"truth":r["truth"],"R82":a82,"R83_fixed":fixed83,
                  "absolute_error_delta":abs(r["truth"]-fixed83)-abs(r["truth"]-a82)})
    current=learner.snapshot()
    first_centers={x["id"]:x["center"] for x in learner.journal if x["to"]=="STABLE"}
    geometry=[float(np.linalg.norm(np.asarray(x["center"])-first_centers[x["id"]]))
              for x in current["elements"] if x["id"] in first_centers and x["state"]=="STABLE"]
    return {"wall_seconds":perf_counter()-t0,"sample_process_ms_p50_p95_p99":np.quantile(perf,[.5,.95,.99]).tolist(),
      "map_update_ms_p50_p95_p99":np.quantile(learner.update_ms,[.5,.95,.99]).tolist(),
      "first_usable_tick":learner.first_usable,"max_stable_center_drift_px":max(geometry,default=None),
      "counts_common_56":totals,"init_common_counts":prefixes,"initialization":warm_results,
      "map_versions":learner.version,"transition_counts":{k:sum(e["to"]==k for e in learner.journal)
            for k in ("CANDIDATE","SUPPORTED","STABLE","UNKNOWN","CONFLICTED","RETIRED")},
      "issued_clearances":len(aide.clearances),"R83_vs_R82_case_times":diffs,
      "snapshots":{t:Counter(x["type"]+"_"+x["state"] for x in ss["elements"]) for t,ss in checkpoint.items()},
      "rss_MiB":psutil.Process().memory_info().rss/2**20}


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    bind(a.out,.55)
    from lifecycle import Lifecycle
    start=perf_counter()
    outputs={}
    for tile in VIEWS:
        outputs[tile]=run_one(a,tile,Lifecycle)
        print(f"{tile} | {outputs[tile]['map_versions']} versions | {perf_counter()-start:.1f}s",flush=True)
    save(a.out/"metrics.json",{"views":outputs,"elapsed_seconds":perf_counter()-start,
          "GPU":"archived detector replay; no new inference or GPU benchmarking","target":"field identity and geometry unverified"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("r81","r83","out"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
