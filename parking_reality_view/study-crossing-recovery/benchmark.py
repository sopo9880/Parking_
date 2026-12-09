"""Test identical frozen observations and separately rendered crossing challenges."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from crossing import Selective, Engine, HERE, center, width, iou
from synthetic_hybrid import CASES, CHALLENGES, texture, scene, signalled_observation, rows
from synthetic_hybrid import CFG, PIXEL_SETTINGS
from archive import read,save

SETTINGS=read(Path(__file__).with_name("protocol.json"))
MODES=("A_center","C_hybrid","D_recovery","E_selective","F_crossing")


class DiagnosticD(Engine):
    """Observe D's first reason for rejecting a default geometric assignment."""
    def __init__(self,fps):
        super().__init__("D_recovery",fps,CFG,PIXEL_SETTINGS)
        self.counter=Counter()

    def detector_candidates(self,key,tr,t,dets,descriptors,proposal,legacy_index):
        result=super().detector_candidates(key,tr,t,dets,descriptors,proposal,legacy_index)
        if legacy_index is None or (result and result[0][1]==legacy_index):
            return result
        row=dets[legacy_index]
        last,old=tr.detector[-1]
        dt=t-last
        velocity=np.zeros(2)
        if len(tr.detector)>1:
            earlier,previous=tr.detector[-2]
            velocity=(center(old[:4])-center(previous[:4]))/max(.1,last-earlier)
            velocity*=min(1.,2.5*width(old)/max(1.,np.linalg.norm(velocity)))
        expected=center(old[:4])+velocity*min(dt,self.cfg["detector_recovery_max_prediction_s"])
        anchor=center(proposal[0]) if proposal is not None else expected
        size=max(width(old),width(row))
        pixel=proposal is not None and iou(row[:4],proposal[0])>=.55
        refs=[v for stamp,v in tr.templates if t-stamp<=self.cfg["appearance_max_age_s"]]
        observed=descriptors[legacy_index]
        similarity=max((float(v@observed) for v in refs),default=None) if observed is not None else None
        nearby=any(k!=legacy_index and (iou(row[:4],other[:4])>.20 or
                   np.linalg.norm(center(row[:4])-center(other[:4]))<.52*size) for k,other in enumerate(dets))
        if self.known_stationary(tr,row[:4]):
            reason="existing_stationary_veto"
        elif int(old[5])!=int(row[5]) or size/min(width(old),width(row))>1.65:
            reason="class_or_scale"
        elif np.linalg.norm(center(row[:4])-anchor)/size>(.30+.13*min(dt,1.8) if tr.missed else .38):
            reason="motion_or_flow_residual"
        elif tr.missed and not pixel and (similarity is None or similarity<self.cfg["appearance_min_similarity"]):
            reason="recovery_appearance_missing_or_low"
        elif nearby and not pixel and (similarity is None or similarity<.62):
            reason="competition_without_appearance"
        else:
            reason="alternate_candidate_or_margin"
        self.counter[("during_recovery:" if tr.missed else "normal:")+reason]+=1
        return result


def engines(fps):
    return {k:(Selective(k,fps,CFG,PIXEL_SETTINGS,SETTINGS) if k in MODES[-2:] else
               DiagnosticD(fps) if k=="D_recovery" else Engine(k,fps,CFG,PIXEL_SETTINGS)) for k in MODES}


def verdict(engine,key,truth,recovery_s,min_correct=2):
    log={t:box for t,box,_ in engine.tracks[key].log}
    count=Counter()
    post=[]
    for t,boxes,visible in truth:
        box=log.get(t)
        label=signalled_observation(np.asarray(box) if box is not None else None,boxes,visible)
        count[label]+=1
        if t>=recovery_s and visible and boxes[0][2]-boxes[0][0]>10.:
            post.append(label)
    return {"recovered":post.count("correct")>=min_correct,"wrong_clip":count["wrong"]>0,
            "wrong_steps":count["wrong"],"correct_steps":count["correct"],
            "unknown_steps":count["unobserved"],"post_unknown_steps":post.count("unobserved"),
            "post_observable_steps":len(post)}


def frozen_trial(kind,fps,seed):
    rng=np.random.default_rng(seed)
    background=rng.integers(42,66,(112,206),dtype=np.uint8)
    target,decoy=texture(rng,28,42),texture(rng,28,42)
    arms=engines(fps)
    step=30//fps
    truth=[]
    for i in sorted(set(range(0,91,2))|set(range(0,91,step))):
        t=i/30
        image,boxes,visible,detector=scene(rng,kind,t,background,target,decoy)
        if i==0:
            if kind=="stationary_decoy":
                for engine in arms.values():
                    engine.refs.extend([(-.45,[boxes[1]]),(-.2,[boxes[1]])])
            source=[boxes[0],*([boxes[1]] if boxes[1] is not None else [])]
            for engine in arms.values():
                engine.update(t,image,rows(source),[("target",boxes[0])])
            continue
        supplied=rows(detector) if i%step==0 else None
        for engine in arms.values():
            engine.update(t,image,supplied,[])
        if i%step==0:
            truth.append((t,boxes,visible))
    scores={name:verdict(arm,"target",truth,1.65) for name,arm in arms.items()}
    preserved=arms["E_selective"].counter["normal_retained"]
    assert preserved==arms["E_selective"].counter["normal_offered"]
    return {"case":kind,"fps":fps,"scores":scores,
            "diagnostics":{k:dict(arms[k].counter) for k in MODES[2:]}}


# The independent suite crosses direction, speed, size, appearance and blockage
# with the exact same deterministic scenes for every arm.
PROFILES=(
    ("opposing_equal",0,180,32,32,1.,.0,.0,False,False),
    ("oblique",25,215,27,33,.85,.2,.30,False,True),
    ("vertical_fast",90,265,30,42,1.15,.45,.30,False,False),
    ("unequal_fast",10,175,42,26,.78,.35,.45,False,True),
    ("near_parallel",5,-155,34,34,1.12,.50,.45,False,False),
    ("long_block",0,180,30,30,1.,.35,.75,False,True),
    ("identical_bounce",0,180,32,32,1.,1.,.40,True,False),
    ("identical_pass",0,180,32,32,1.,1.,.40,False,True)
)


def draw_clipped(gray,chip,at):
    h,w=chip.shape
    left,top=np.rint(at-np.array([w/2,h/2])).astype(int)
    a,b=max(0,left),max(0,top)
    c,d=min(gray.shape[1],left+w),min(gray.shape[0],top+h)
    if c>a and d>b:
        gray[b:d,a:c]=chip[b-top:d-top,a-left:c-left]
    return np.array([a,b,max(a,c),max(b,d)],float)


def motion(angle,speed):
    radians=np.deg2rad(angle)
    return speed*np.array([np.cos(radians),np.sin(radians)])


def extended_trial(profile,fps,seed):
    label,a,b,s1,s2,size,similarity,blind,bounce,tracked=profile
    rng=np.random.default_rng(seed)
    surface=rng.integers(42,63,(192,278),dtype=np.uint8)
    first=texture(rng,30,44)
    independent=texture(rng,30,44)
    rival=cv.resize(np.uint8(np.rint(first*similarity+independent*(1-similarity))),
                    (round(44*size),round(30*size)),interpolation=cv.INTER_LINEAR)
    pivot=np.array([139.,96.])
    dt=motion(a,s1),motion(b,s2)
    arms=engines(fps)
    step=30//fps
    witnesses={"target":[],"rival":[]}
    for i in sorted(set(range(0,145,2))|set(range(0,145,step))):
        t=i/30
        delta=t-2.4
        separate=abs(delta) <= blind/2
        dd=-abs(delta) if bounce else delta
        gray=surface.copy()
        one=draw_clipped(gray,first,pivot+dt[0]*dd)
        two=draw_clipped(gray,rival,pivot+dt[1]*dd)
        inter=np.maximum(0,np.minimum(one[2:],two[2:])-np.maximum(one[:2],two[:2])).prod()
        target_visible=not separate and inter<.55*np.prod(one[2:]-one[:2])
        rival_visible=not separate
        if separate:
            gray[69:123,100:179]=78
        detections=[box for box,valid in ((one,target_visible),(two,rival_visible)) if valid]
        if i==0:
            seeds=[("target",one)]+([("rival",two)] if tracked else [])
            for arm in arms.values():
                arm.update(t,gray,rows(detections),seeds)
            continue
        supplied=rows(detections) if i%step==0 else None
        for arm in arms.values():
            arm.update(t,gray,supplied,[])
        if i%step==0:
            witnesses["target"].append((t,(one,two),target_visible))
            witnesses["rival"].append((t,(two,one),rival_visible))
    scores={k:{key:verdict(arm,key,witnesses[key],3.05) for key in arm.tracks} for k,arm in arms.items()}
    for arm in (arms["E_selective"],arms["F_crossing"]):
        # Matched detector rows can be consumed by at most one local ID.
        own={}
        for key,track in arm.tracks.items():
            for t,b,state in track.log:
                if state=="DETECTION":
                    box=(t,tuple(b))
                    assert box not in own or own[box]==key
                    own[box]=key
    return {"profile":label,"fps":fps,"unidentifiable":similarity==1.,
            "scores":scores,"F_states":dict(arms["F_crossing"].counter)}


def sums(items):
    return {k:{name:sum(row[k][name] for row in items) for name in (
        "recovered","wrong_clip","wrong_steps","correct_steps","unknown_steps",
        "post_unknown_steps","post_observable_steps")} for k in MODES}


def run(out):
    cv.setNumThreads(2)
    base=[frozen_trial(c,fps,seed) for fps in (2,5) for c in CASES for seed in (603,604,605)]
    extension=[extended_trial(profile,fps,SETTINGS["independent_seed"]+seed)
               for profile in PROFILES for fps in (2,5) for seed in range(3)]
    standard=sums([row["scores"] for row in base])
    challenge=sums([row["scores"] for row in base if row["case"] in CHALLENGES])
    cases={case:sums([row["scores"] for row in base if row["case"]==case]) for case in CASES}
    diagnostics={}
    for key in MODES[2:]:
        counter=Counter()
        for row in base:
            counter.update(row["diagnostics"][key])
        diagnostics[key]=dict(counter)
    for key in MODES[:3]:
        previous=read(HERE/"reports"/"parking-hybrid-recovery"/"metrics.json")["synthetic"]["totals"][key]
        if challenge[key]["recovered"]!=previous["recovered_clips"] or standard[key]["wrong_clip"]!=previous["wrong_merge_clips"]:
            raise ValueError("The frozen A/C/D comparison no longer matches the preceding experiment")
    independent={}
    for kind in ("identifiable","ambiguous"):
        subset=[row for row in extension if row["unidentifiable"]==(kind=="ambiguous")]
        observations=[{k:row["scores"][k][target] for k in MODES}
                      for row in subset for target in row["scores"]["F_crossing"]]
        independent[kind]={"clips":len(subset),"tracked_targets":len(observations),"metrics":sums(observations)}
    regular={mode:sums([row["scores"] for row in base if row["case"] in ("clear","jitter","clipped")])[mode]
             for mode in MODES}
    f=standard["F_crossing"]
    positive=independent["identifiable"]
    ambiguous=independent["ambiguous"]
    gate={"frozen_recovery":challenge["F_crossing"]["recovered"]>=SETTINGS["existing_recovery_min"],
          "frozen_wrong_merges":f["wrong_clip"]<=SETTINGS["existing_wrong_merge_max"],
          "expanded_identifiable_recovery":positive["metrics"]["F_crossing"]["recovered"]>=
                      SETTINGS["independent_identifiable_recovery_fraction_min"]*positive["tracked_targets"],
          "expanded_ambiguous_wrong_merges":ambiguous["metrics"]["F_crossing"]["wrong_clip"]<=
                      SETTINGS["independent_ambiguous_wrong_merge_max"]}
    save(out,{"frozen_clips":len(base),"frozen_challenge_clips":sum(row["case"] in CHALLENGES for row in base),
              "standard":standard,"challenge":challenge,"cases":cases,"diagnostics":diagnostics,
              "non_crossing_controls":regular,"expanded":independent,"expanded_clips":len(extension),
              "expanded_profiles":{profile[0]:[{"fps":r["fps"],"F_states":r["F_states"],"scores":r["scores"]}
                                               for r in extension if r["profile"]==profile[0]]
                                   for profile in PROFILES},"gate":gate,"field_eligible":all(gate.values())})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
