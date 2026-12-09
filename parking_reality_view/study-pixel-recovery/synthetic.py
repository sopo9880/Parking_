"""Generate labelled motion, detector gaps, occlusion and stationary decoys in pixels."""
import argparse
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

from archive import read, save
from pixel import Track, intersection, iou, step
from run_study import independently_stationary
from motion import match

HERE=Path(__file__).resolve().parent
CFG=read(HERE/"protocol.json")
CASES=("clear","short_missing_detection","long_missing_detection","occluder",
       "stationary_decoy","crossing","clipped","jitter")


def texture(rng, h, w):
    patch= rng.integers(60,224,(h,w),dtype=np.uint8)
    patch=cv.GaussianBlur(patch,(3,3),.65)
    cv.line(patch,(4,4),(w-4,h-8),38,2)
    cv.rectangle(patch,(7,5),(w-10,13),200,1)
    return patch


def draw(frame, patch, x, y):
    h,w=patch.shape
    l,r=max(0,x),min(frame.shape[1],x+w)
    if r>l:
        frame[y:y+h,l:r]=patch[:,l-x:r-x]
    return np.array([l,y,r,y+h],dtype=float)


def signalled_observation(box,targets,visible):
    if box is None:
        return "unobserved"
    target,other=targets
    active=iou(target,box)
    different=iou(other,box) if other is not None else 0.
    if different>=.48 and different>active+.1:
        return "wrong"
    if visible and active>=.50 and (other is None or active-different>=.12):
        return "correct"
    if not visible:
        return "unsupported_while_hidden"
    return "unresolved"


def scene(rng, kind, t, background, target, decoy):
    image=background.copy()
    x=24+round(t*28)
    if kind=="clipped":
        x=153+round(t*18)
    y=42
    car=draw(image,target,x,y)
    second=None
    if kind=="stationary_decoy":
        second=draw(image,decoy,55,y)
    elif kind=="crossing":
        second=draw(image,decoy,142-round(t*30),y+10)
    hidden=False
    if kind=="occluder" and 1.05<=t<=1.40:
        l,_,r,_=car.astype(int)
        image[y:y+28,l:r]=background[y:y+28,l:r]
        cv.rectangle(image,(l,y),(r,y+28),85,-1)
        hidden=True
    hidden|=second is not None and intersection(car,second)>.55*max(1.,(car[2]-car[0])*(car[3]-car[1]))
    missing=(kind=="short_missing_detection" and 1.<=t<1.65 or
             kind=="long_missing_detection" and .8<=t<2.1 or
             kind=="stationary_decoy" and .75<t<1.8)
    detections=[]
    if not (hidden or missing) and car[2]-car[0]>10:
        wobble=rng.integers(-5,6,2) if kind=="jitter" else np.zeros(2)
        detections.append(car+np.r_[wobble,wobble])
    if second is not None:
        detections.append(second)
    return image,(car,second),not hidden,detections


def baseline_advance(seen,last,t,dets,history,fps):
    if last is None or t-last[0]>2.5:
        return None
    pad=lambda box:np.r_[box,.9,2]
    indices=match([pad(last[1])],[pad(box) for box in dets],min(.75,.33+1/fps))
    j=indices.get(0)
    if j is None or independently_stationary(dets[j],history,seen,0):
        return None
    return dets[j]


def test_clip(kind,fps,seed):
    rng=np.random.default_rng(seed)
    background=rng.integers(42,66,(112,206),dtype=np.uint8)
    target,decoy=texture(rng,28,42),texture(rng,28,42)
    pixels={}
    legacy=None
    ref=deque()
    pixel_ref=deque()
    anchor_at={}
    legacy_seen={}
    identities={"center":[],"pixel":[]}
    heldout_refs={"center":[],"pixel":[]}
    frame_step=30//fps
    for i in sorted(set(range(0,91,2))|set(range(0,91,frame_step))):
        t=i/30
        image,truth,visible,dets=scene(rng,kind,t,background,target,decoy)
        # A synthetic detector tick is also included if it falls between regular frames.
        anchor=i%frame_step==0
        if not pixels:
            tr=Track.open(t,image,truth[0],dets)
            pixels["target"]=tr
            legacy=(t,truth[0])
            anchor_at[t]=truth[0]
            legacy_seen[t]=truth[0]
            if kind=="stationary_decoy":
                ref.extend([(-.45,[truth[1]]),(-.2,[truth[1]])])
                pixel_ref.extend(ref)
            continue
        feed=anchor and i//frame_step%CFG["validation_anchor_period"]!=0
        stationary={j for j,box in enumerate(dets) if independently_stationary(box,pixel_ref,anchor_at,0)}
        step(pixels,t,image,dets if feed else None,{"target":stationary},CFG)
        tr=pixels["target"]
        if feed:
            pixel_ref.append((t,dets))
            if tr.last==t:
                anchor_at[t]=tr.box
        if anchor:
            new=baseline_advance(legacy_seen,legacy,t,dets,ref,fps)
            if new is not None:
                legacy=(t,new)
                legacy_seen[t]=new
            ref.append((t,dets))
            current=(legacy[1] if legacy[0]==t else None,tr.box if tr.last==t else None)
            for mode,box in zip(identities,current,strict=True):
                label=signalled_observation(box,truth,visible)
                identities[mode].append(label)
                if t>=1.65 and visible and truth[0][2]-truth[0][0]>10:
                    heldout_refs[mode].append(label)
    return {mode:{"correct_anchor_steps":labels.count("correct"),
                  "wrong_anchor_steps":labels.count("wrong"),
                  "hidden_anchor_steps":labels.count("unsupported_while_hidden"),
                  "post_challenge_recovered":bool(heldout_refs[mode] and heldout_refs[mode].count("correct")>=2),
                  "wrong_identity":("wrong" in labels)}
            for mode,labels in identities.items()}


def smoke():
    blank=np.zeros((80,105),np.uint8)
    box=np.array([10.,10.,75.,60.])
    tr=Track.open(0,blank,box)
    assert tr.reason=="seed_texture"
    step({"seed":tr},.1,blank,[],{},CFG)
    assert len(tr.observations)==1

    rng=np.random.default_rng(7)
    base=np.full((100,120),45,np.uint8)
    original=base.copy()
    draw(original,texture(rng,28,42),15,20)
    tr=Track.open(0,original,np.array([15.,20.,57.,48.]))
    step({"seed":tr},.4,base,[],{},CFG)
    assert tr.reason=="pixel_gap"
    assert len(tr.observations)==1


def main(out):
    cv.setNumThreads(2)
    smoke()
    groups=[]
    modes=("center","pixel")
    recovery_cases={"short_missing_detection","long_missing_detection","occluder","stationary_decoy","crossing"}
    for fps in (2,5):
        for case in CASES:
            for seed in (603,604,605):
                groups.append({"fps":fps,"case":case,**test_clip(case,fps,seed)})
    counts={}
    for mode in modes:
        challenge=[x for x in groups if x["case"] in recovery_cases]
        counts[mode]={"challenge_clips":len(challenge),
                      "recovered_clips":sum(x[mode]["post_challenge_recovered"] for x in challenge),
                      "wrong_merge_clips":sum(x[mode]["wrong_identity"] for x in groups),
                      "total_clips":len(groups)}
        row=counts[mode]
        row["recovery_rate"]=row["recovered_clips"]/row["challenge_clips"]
        row["wrong_merge_clip_rate"]=row["wrong_merge_clips"]/row["total_clips"]
    by_case={}
    for case in CASES:
        by_case[case]={mode:{"correct_steps":sum(x[mode]["correct_anchor_steps"] for x in groups if x["case"]==case),
                            "wrong_steps":sum(x[mode]["wrong_anchor_steps"] for x in groups if x["case"]==case),
                            "unsupported_hidden_steps":sum(x[mode]["hidden_anchor_steps"] for x in groups if x["case"]==case),
                            "recovered_clips":sum(x[mode]["post_challenge_recovered"] for x in groups if x["case"]==case)}
                       for mode in modes}
    save(out,{"synthetic_clips":len(groups),"case_types":len(CASES),"assertions":"passed",
              "totals":counts,"cases":by_case})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
