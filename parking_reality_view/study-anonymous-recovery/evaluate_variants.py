"""Run F/G/H/I on development fixtures and separately on sealed validation."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch as replace_for_trial

import cv2 as cv
import numpy as np

from anonymous import Anonymous, center, iou, width
from crossing import patch
from validation import HERE, RECIPE_PATH, manifest, clip
import benchmark as prior
from archive import read,save

SETTINGS=read(HERE/"protocol.json")
MODES=("F_crossing","G_paths","H_occlusion","I_stationary")
PREVIOUS=HERE.parent/"reports"/"parking-crossing-recovery"/"metrics.json"
SCORE_KEYS=("recovered","wrong_clip","wrong_steps","correct_steps","unknown_steps",
            "post_unknown_steps","post_observable_steps")


class TraceF(prior.Selective):
    """Record each F gate without changing its choices."""
    def __init__(self,fps):
        super().__init__("F_crossing",fps,prior.CFG,prior.PIXEL_SETTINGS,prior.SETTINGS)
        self.audit=defaultdict(Counter)

    def detect_groups(self,t,dets,normal,active):
        before=set(self.holds)
        super().detect_groups(t,dets,normal,active)
        for key,h in self.holds.items():
            if key not in before:
                self.audit[key]["group_started"]+=1
                if not h.other.patches:
                    self.audit[key]["rival_template_unavailable"]+=1

    def exit_options(self,key,t,dets,image,occupied):
        h=self.holds[key]
        own,rival=h.own,h.other
        predicted,other=own.at(t),rival.at(t)
        diagnostics=self.audit[key]
        if not len(dets):
            diagnostics["no_detection_at_group_update"]+=1
        elif t<=h.started or np.linalg.norm(predicted-other)<.70*max(width(own.row),width(rival.row)):
            diagnostics["predicted_tracks_not_separated"]+=1
        else:
            for j,row in enumerate(dets):
                box=row[:4]
                if j in occupied or self.known_stationary(self.tracks[key],box):
                    diagnostics["occupied_or_stationary"]+=1
                    continue
                scale=max(width(own.row),width(row))
                here=center(box)
                error=float(np.linalg.norm(here-predicted))/scale
                rival_error=float(np.linalg.norm(here-other))/scale
                if error>self.settings["group_position_error_width"]:
                    diagnostics["fixed_prediction_outside_bound"]+=1
                    continue
                if rival_error-error<self.settings["group_position_margin_width"]:
                    diagnostics["rival_trajectory_not_distinct"]+=1
                    continue
                if not .60<=width(row)/width(own.row)<=1.65:
                    diagnostics["size_outside_bound"]+=1
                    continue
                if any(i!=j and (iou(box,other_row[:4])>.23 or
                       np.linalg.norm(here-center(other_row[:4]))<.62*scale) for i,other_row in enumerate(dets)):
                    diagnostics["detections_still_overlap"]+=1
                    continue
                current=patch(image,box)
                if current is None or not own.patches:
                    diagnostics["appearance_missing"]+=1
                    continue
                sim=max(float(current@p) for p in own.patches)
                rival_sim=max((float(current@p) for p in rival.patches),default=-1.)
                if sim<self.settings["group_descriptor_min"] or (rival_sim>=.50 and sim-rival_sim<.12):
                    diagnostics["appearance_not_distinct"]+=1
                else:
                    diagnostics["candidate_supported"]+=1
        result=super().exit_options(key,t,dets,image,occupied)
        if result:
            diagnostics["local_exit_proposal"]+=1
        return result

    def update(self,t,image,detector,arrivals,seed_only=False):
        before=set(self.holds)
        super().update(t,image,detector,arrivals,seed_only)
        for key in before-set(self.holds):
            reason=self.tracks[key].closing
            name="group_expired" if reason=="unresolved_crossing_timeout" else "group_resolved"
            self.audit[key][name]+=1


def engines(fps,include_compat=False):
    bank={mode:Anonymous(mode,fps,prior.CFG,prior.PIXEL_SETTINGS,prior.SETTINGS,SETTINGS) for mode in MODES[1:]}
    bank["F_crossing"]=TraceF(fps)
    if include_compat:
        bank["E_selective"]=prior.Selective("E_selective",fps,prior.CFG,prior.PIXEL_SETTINGS,prior.SETTINGS)
    return bank


def integrity(bank):
    for engine in bank.values():
        used={}
        for key,track in engine.tracks.items():
            for at,box,state in track.log:
                if state=="UNKNOWN":
                    if box is not None:
                        raise ValueError("UNKNOWN emitted a position")
                if state!="DETECTION":
                    continue
                fingerprint=(at,tuple(box))
                if fingerprint in used and used[fingerprint]!=key:
                    raise ValueError("Two identities consumed the same detection")
                used[fingerprint]=key


def summarize(rows):
    return {mode:{k:sum(r[mode][k] for r in rows) for k in SCORE_KEYS} for mode in MODES}


def observe_fixture(fn,*args):
    captured={}
    def factory(fps):
        captured.update(engines(fps,include_compat=True))
        return captured
    with replace_for_trial.object(prior,"engines",factory), replace_for_trial.object(prior,"MODES",MODES):
        output=fn(*args)
    integrity(captured)
    output["f_audit"]={k:dict(row) for k,row in captured["F_crossing"].audit.items()}
    output["algorithm_diagnostics"]={key:dict(captured[key].diag) for key in MODES[1:]}
    return output


def phase_development(out):
    cv.setNumThreads(2)
    base=[observe_fixture(prior.frozen_trial,c,fps,seed) for fps in (2,5)
          for c in prior.CASES for seed in (603,604,605)]
    extra=[observe_fixture(prior.extended_trial,p,fps,prior.SETTINGS["independent_seed"]+seed)
           for p in prior.PROFILES for fps in (2,5) for seed in range(3)]
    all_base=summarize([r["scores"] for r in base])
    challenging=summarize([r["scores"] for r in base if r["case"] in prior.CHALLENGES])
    controls=summarize([r["scores"] for r in base if r["case"] in ("clear","jitter","clipped")])
    extra_groups={}
    by_profile={}
    f_trace={}
    variant_diagnostics={mode:Counter() for mode in MODES[1:]}
    for r in base+extra:
        for mode in MODES[1:]:
            variant_diagnostics[mode].update(r["algorithm_diagnostics"][mode])
    for r in base:
        if r["case"]=="stationary_decoy" and not r["scores"]["F_crossing"]["recovered"]:
            f_trace.setdefault("stationary_decoy",Counter()).update(r["f_audit"].get("target",{}))
    for name in ("identifiable","ambiguous"):
        cluster=[r for r in extra if r["unidentifiable"]==(name=="ambiguous")]
        rows=[{k:r["scores"][k][target] for k in MODES}
              for r in cluster for target in r["scores"]["F_crossing"]]
        extra_groups[name]={"targets":len(rows),"clips":len(cluster),"metrics":summarize(rows)}
    for profile,*_ in prior.PROFILES:
        cluster=[r for r in extra if r["profile"]==profile]
        targets=[{m:r["scores"][m][k] for m in MODES}
                 for r in cluster for k in r["scores"]["F_crossing"]]
        failed=Counter()
        cases=0
        for r in cluster:
            for key,value in r["scores"]["F_crossing"].items():
                if not value["recovered"]:
                    traces=r["f_audit"].get(key,{})
                    cases+=1
                    if not traces.get("group_started"):
                        failed["missing_group"]+=1
                    failed.update(traces)
        by_profile[profile]={"targets":len(targets),"metrics":summarize(targets),
                             "F_unrecovered_targets":cases,"F_gate_trace_counts":dict(failed)}
    previous=read(PREVIOUS)
    for observed,expected in ((all_base["F_crossing"],previous["standard"]["F_crossing"]),
                              (challenging["F_crossing"],previous["challenge"]["F_crossing"]),
                              (extra_groups["identifiable"]["metrics"]["F_crossing"],
                               previous["expanded"]["identifiable"]["metrics"]["F_crossing"]),
                              (extra_groups["ambiguous"]["metrics"]["F_crossing"],
                               previous["expanded"]["ambiguous"]["metrics"]["F_crossing"])):
        if observed!=expected:
            raise ValueError("F did not reproduce the frozen previous result")
    save(out,{"base_clips":len(base),"extra_clips":len(extra),"base":all_base,"base_challenges":challenging,
              "controls":controls,"base_by_case":{c:summarize([r["scores"] for r in base if r["case"]==c])
                                                   for c in prior.CASES},
              "extension":extra_groups,"extension_by_profile":by_profile,
              "F_failed_base_examples":{k:dict(v) for k,v in f_trace.items()},
              "variant_diagnostics":{k:dict(v) for k,v in variant_diagnostics.items()}})


def sealed_trial(p,fps,seed,recipe):
    bank=engines(fps)
    witnesses={"target":[],"rival":[]}
    for at,image,detectors,boxes,vis in clip(p,fps,seed,recipe):
        if at==0:
            seeds=[("target",boxes[0])]+([("rival",boxes[1])] if p["dual"] else [])
            for engine in bank.values():
                engine.update(at,image,prior.rows(detectors),seeds)
            continue
        # Only detections, image and the shared seed enter the tracker.
        for engine in bank.values():
            engine.update(at,image,prior.rows(detectors) if detectors is not None else None,[])
        if detectors is not None:
            witnesses["target"].append((at,boxes,vis[0]))
            witnesses["rival"].append((at,boxes[::-1],vis[1]))
    integrity(bank)
    scored={k:{target:prior.verdict(engine,target,witnesses[target],recipe["post_score_s"])
               for target in engine.tracks} for k,engine in bank.items()}
    return {"label":p["name"],"ambiguous":p.get("ambiguous",False),"scores":scored}


def phase_sealed(out):
    expected=read(HERE/"validation_seal.json")
    if manifest()!=expected:
        raise ValueError("Validation input, truth or software differs from the seal")
    recipe=read(RECIPE_PATH)
    batches=[sealed_trial(p,fps,seed,recipe) for p in recipe["profiles"]
             for fps in recipe["fps"] for seed in recipe["seeds"]]
    summary={}
    for label,predicate in [
        ("identifiable",lambda r:not r["ambiguous"]),("ambiguous",lambda r:r["ambiguous"]),
        *((p["name"],lambda r,name=p["name"]:r["label"]==name) for p in recipe["profiles"])]:
        subset=[r for r in batches if predicate(r)]
        quantified=[{k:r["scores"][k][target] for k in MODES}
                    for r in subset for target in r["scores"]["F_crossing"]]
        summary[label]={"clips":len(subset),"targets":len(quantified),"metrics":summarize(quantified)}
    save(out,{"clips":len(batches),"validation_seal_sha256":sha256(
        (HERE/"validation_seal.json").read_text(encoding="utf-8").encode()).hexdigest(),
        "seal_verified":True,"summary":summary})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("development","sealed"))
    parser.add_argument("out",type=Path)
    arguments=parser.parse_args()
    if arguments.out.exists():
        raise FileExistsError("Run output already exists")
    (phase_development if arguments.phase=="development" else phase_sealed)(arguments.out)
