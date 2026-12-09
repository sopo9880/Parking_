"""Trace the first wrong identity without changing any F/G/H/I decision."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import sys

import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"study-anonymous-recovery"))
import evaluate_variants as old
from anonymous import Anonymous, center, width
from archive import read,save
from validation import clip,RECIPE_PATH,manifest
from synthetic_hybrid import signalled_observation
from crossing import iou,match


def rowkey(row):
    return tuple(np.asarray(row[:4]).tolist())


def signatures(samples):
    return tuple((t,sha256(vector.tobytes()).hexdigest()) for t,vector in samples)


class Trace:
    """Observe source proposals, committed detection, and all resulting updates."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.events=defaultdict(dict)
        self.stage={}
        self.group_started={}

    def detect_groups(self,t,dets,normal,active):
        before=set(self.holds)
        super().detect_groups(t,dets,normal,active)
        for k in set(self.holds)-before:
            self.group_started.setdefault(k,[]).append(t)

    def detector_candidates(self,key,track,t,dets,*args):
        found=super().detector_candidates(key,track,t,dets,*args)
        if found:
            self.stage.setdefault(key,{})["generic_recovery"]=rowkey(dets[found[0][1]])
        return found

    def exit_options(self,key,t,dets,*args):
        found=super().exit_options(key,t,dets,*args)
        if found:
            self.stage.setdefault(key,{})["f_exit"]=rowkey(dets[found[0][1]])
        return found

    def suspended_options(self,key,h,t,dets,*args):
        out=super().suspended_options(key,h,t,dets,*args)
        self.stage.setdefault(key,{})["anonymous_candidates"]=[rowkey(dets[j]) for j,_ in out]
        return out

    def assignment(self,t,dets,image,active,hints):
        previous_holds=dict(self.holds)
        held=set(previous_holds)
        self.stage={}
        keys=list(active)
        standard=match([active[k].detector[-1][1] for k in keys],dets,min(.75,.33+1/self.fps))
        for i,j in standard.items():
            self.stage.setdefault(keys[i],{})["normal_candidate"]=rowkey(dets[j])
        assigned=super().assignment(t,dets,image,active,hints)
        for k in active:
            trace=self.stage.get(k,{})
            trace["group_held_before"]=k in held
            trace["group_held_after"]=k in self.holds
            trace["detections"]=[rowkey(r) for r in dets]
            if k in held and k not in self.holds and k in assigned:
                h=previous_holds[k]
                relative=h.other.at(t)-h.own.at(t)
                delta=h.other.velocity-h.own.velocity
                trace["group_release"]={"started":h.started,"t":t,
                    "predicted_approaching":bool(relative@delta<0.),
                    "predicted_separation_widths":float(np.linalg.norm(relative)/max(width(h.own.row),width(h.other.row)))}
            if k in assigned:
                selected=rowkey(dets[assigned[k]])
                if k in held and trace.get("f_exit")==selected:
                    route="f_exit"
                elif k in held and selected in trace.get("anonymous_candidates",[]):
                    route="anonymous_exit"
                elif trace.get("generic_recovery")==selected:
                    route="generic_recovery"
                elif trace.get("normal_candidate")==selected:
                    route="normal"
                else:
                    route="other_detection"
                trace.update({"branch":route,"selected":selected})
            self.events[k][t]=trace
        return assigned

    def update(self,t,image,detector,arrivals,seed_only=False):
        before={k:(signatures(tr.templates),len(tr.detector),tr.detector[-1][0])
                for k,tr in self.tracks.items()}
        super().update(t,image,detector,arrivals,seed_only)
        for k,tr in self.tracks.items():
            event=self.events[k].get(t)
            if event is None or k not in before:
                continue
            previous,_,last=before[k]
            event["template_changed"]=signatures(tr.templates)!=previous
            event["geometry_changed"]=tr.detector[-1][0]!=last


class TracedF(Trace,old.TraceF):
    pass


class TracedAnonymous(Trace,Anonymous):
    pass


def engines(fps,replacement=None):
    bank={"F_crossing":TracedF(fps)}
    for mode in old.MODES[1:]:
        bank[mode]=TracedAnonymous(mode,fps,old.prior.CFG,old.prior.PIXEL_SETTINGS,old.prior.SETTINGS,old.SETTINGS)
    if replacement is not None:
        bank["J_corrected"]=replacement(fps)
    return bank


def replay(profile,fps,seed,recipe,replacement=None):
    bank=engines(fps,replacement)
    truth={}
    for at,image,detections,boxes,visible in clip(profile,fps,seed,recipe):
        if not at:
            starting=[("target",boxes[0])]+([("rival",boxes[1])] if profile["dual"] else [])
            for engine in bank.values():
                engine.update(at,image,old.prior.rows(detections),starting)
            continue
        supplied=old.prior.rows(detections) if detections is not None else None
        for engine in bank.values():
            engine.update(at,image,supplied,[])
        if detections is not None:
            truth[at]=(boxes,visible)
    old.integrity(bank)
    output={}
    for mode,engine in bank.items():
        output[mode]={}
        for key,track in engine.tracks.items():
            n=0 if key=="target" else 1
            known=[(at,boxes if not n else boxes[::-1],vis[n]) for at,(boxes,vis) in truth.items()]
            used={time:(box,state) for time,box,state in track.log}
            audit=[]
            for at,boxes,visible in known:
                box,state=used.get(at,(None,"UNKNOWN"))
                label=signalled_observation(np.asarray(box) if box is not None else None,boxes,visible)
                event=engine.events[key].get(at,{})
                if label=="wrong":
                    releases=[{**previous["group_release"],"branch":previous.get("branch")}
                              for time,previous in engine.events[key].items() if time<=at and "group_release" in previous]
                    audit.append({"t":at,"branch":event.get("branch",state.lower()),
                                  "group_held_before":event.get("group_held_before",False),
                                  "group_started_asof":[s for s in engine.group_started.get(key,[]) if s<=at],
                                  "available_detections":len(event.get("detections",[])),
                                  "correct_detection_available":any(iou(np.asarray(b),boxes[0])>=.5
                                                                      for b in event.get("detections",[])),
                                  "last_group_release":releases[-1] if releases else None,
                                  "geometry_changed":event.get("geometry_changed",False),
                                  "template_changed":event.get("template_changed",False)})
            output[mode][key]={"scored":old.prior.verdict(engine,key,known,recipe["post_score_s"]),
                               "wrong":audit}
    return output


def summarize(clips):
    totals={}
    modes=list(clips[0]["results"])
    for mode in modes:
        by_first,all_branch=Counter(),Counter()
        cases=[]
        n_obs=0
        for row in clips:
            for key,data in row["results"][mode].items():
                n_obs+=data["scored"]["post_observable_steps"]
                times=data["wrong"]
                if not times:
                    continue
                ref=row["case"]+[key]
                by_first[times[0]["branch"]]+=1
                all_branch.update(v["branch"] for v in times)
                cases.append({"target":ref,"first":times[0],
                              "wrong_times":[x["t"] for x in times],
                              "geometry_mutations":sum(x["geometry_changed"] for x in times),
                              "template_mutations":sum(x["template_changed"] for x in times)})
        totals[mode]={"targets_with_wrong_merge":len(cases),"wrong_observations":sum(all_branch.values()),
                      "first_by_branch":dict(by_first),"all_by_branch":dict(all_branch),"targets":cases}
    f=totals["F_crossing"]["targets"]
    comparisons={}
    for mode in old.MODES[1:]:
        vals=totals[mode]["targets"]
        equal_targets={tuple(x["target"]) for x in vals}=={tuple(x["target"]) for x in f}
        comparisons[mode]={"same_targets":equal_targets,
                           "same_times_per_target":sorted((x["target"],x["wrong_times"]) for x in vals)==
                                                   sorted((x["target"],x["wrong_times"]) for x in f)}
    return {"totals":totals,"comparison_to_F":comparisons,"clips":len(clips)}


def run(out):
    cv.setNumThreads(2)
    if manifest()!=read(old.HERE/"validation_seal.json"):
        raise ValueError("Old sealed material differs from the archived manifest")
    recipe=read(RECIPE_PATH)
    trials=[{"case":[profile["name"],fps,seed],"results":replay(profile,fps,seed,recipe)}
            for profile in recipe["profiles"] for fps in recipe["fps"] for seed in recipe["seeds"]]
    aggregate=summarize(trials)
    for mode in old.MODES:
        counts=aggregate["totals"][mode]
        if (counts["targets_with_wrong_merge"],counts["wrong_observations"])!=(13,149):
            raise ValueError(f"Trace did not reproduce {mode}: {counts['targets_with_wrong_merge']}, "
                             f"{counts['wrong_observations']}")
    save(out,aggregate)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out)
