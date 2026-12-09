"""Score all four modes on the original 48 deterministic labelled image clips."""
import argparse
import importlib.util
from pathlib import Path

import cv2 as cv
import numpy as np

from hybrid import Engine, MODES, HERE, center
from field import CFG, PIXEL_SETTINGS
from archive import save
spec=importlib.util.spec_from_file_location("pixel_recovery_fixtures",HERE/"study-pixel-recovery"/"synthetic.py")
fixtures=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
CASES,texture,scene,signalled_observation=fixtures.CASES,fixtures.texture,fixtures.scene,fixtures.signalled_observation

CHALLENGES={"short_missing_detection","long_missing_detection","occluder","stationary_decoy","crossing"}


def rows(boxes):
    return [np.r_[box,.9,2] for box in boxes]


def test(kind,fps,seed):
    rng=np.random.default_rng(seed)
    background=rng.integers(42,66,(112,206),dtype=np.uint8)
    target,decoy=texture(rng,28,42),texture(rng,28,42)
    arms={k:Engine(k,fps,CFG,PIXEL_SETTINGS) for k in MODES}
    frame_step=30//fps
    truth={}
    for i in sorted(set(range(0,91,2))|set(range(0,91,frame_step))):
        t=i/30
        image,boxes,visible,detector=scene(rng,kind,t,background,target,decoy)
        if i==0:
            if kind=="stationary_decoy":
                for engine in arms.values():
                    engine.refs.extend([(-.45,[boxes[1]]),(-.2,[boxes[1]])])
            trusted=[boxes[0],*([boxes[1]] if boxes[1] is not None else [])]
            for engine in arms.values():
                engine.update(t,image,rows(trusted),[("target",boxes[0])])
            continue
        is_anchor=i%frame_step==0
        truth[t]=(boxes,visible,is_anchor)
        supplied=rows(detector) if is_anchor else None
        for engine in arms.values():
            engine.update(t,image,supplied,[])
    verdict={}
    for name,engine in arms.items():
        by_time={t:(box,status) for t,box,status in engine.tracks["target"].log}
        all_error,correct_error=[],[]
        correct_by_time={}
        anchor_labels,missing_labels=[],[]
        positive=0
        for t,(boxes,visible,is_anchor) in truth.items():
            got,status=by_time.get(t,(None,"UNKNOWN"))
            label=signalled_observation(np.asarray(got) if got is not None else None,boxes,visible)
            if is_anchor:
                anchor_labels.append(label)
                if t>=1.65 and visible and label=="correct" and boxes[0][2]-boxes[0][0]>10:
                    positive+=1
                if ((kind=="short_missing_detection" and 1<=t<1.65) or
                    (kind=="long_missing_detection" and .8<=t<2.1)):
                    missing_labels.append(label)
            if got is not None and visible and boxes[0][2]-boxes[0][0]>10:
                error=float(np.linalg.norm(center(np.asarray(got))-center(boxes[0])))
                all_error.append(error)
                if label=="correct":
                    correct_error.append(error)
                    correct_by_time[t]=error
        verdict[name]={"post_challenge_recovered":positive>=2,"wrong_identity":"wrong" in anchor_labels,
                       "wrong_anchor_steps":anchor_labels.count("wrong"),
                       "correct_anchor_steps":anchor_labels.count("correct"),
                       "unsupported_hidden_anchor_steps":anchor_labels.count("unsupported_while_hidden"),
                       "correct_during_detector_gap":missing_labels.count("correct"),
                       "observed_error":all_error,"correct_error":correct_error,"correct_by_time":correct_by_time,
                       "detector_resumes":engine.tracks["target"].diagnostics["detector_resume"]}
    shared=set.intersection(*(set(r["correct_by_time"]) for r in verdict.values()))
    for row in verdict.values():
        row["shared_correct_errors"]=[row["correct_by_time"].pop(t) for t in sorted(shared)]
        del row["correct_by_time"]
    return verdict


def stats(errors):
    if not errors:
        return {"count":0,"center_mae_px":None,"center_rmse_px":None}
    a=np.asarray(errors)
    return {"count":len(a),"center_mae_px":round(float(a.mean()),4),
            "center_rmse_px":round(float(np.sqrt(np.mean(a*a))),4)}


def validate_invariants():
    blank=np.zeros((112,206),np.uint8)
    b=np.array([24.,42.,66.,70.])
    engines={mode:Engine(mode,2,CFG,PIXEL_SETTINGS) for mode in MODES}
    for mode,engine in engines.items():
        engine.update(0,blank,rows([b]),[("target",b)])
        engine.update(.2,blank,None,[])
        engine.update(.5,blank,rows([b+np.array([1,0,1,0])]),[])
        if mode in ("A_center","C_hybrid","D_recovery"):
            assert engines[mode].tracks["target"].log[-1][2]=="DETECTION"
            assert engines[mode].tracks["target"].log[-2][2]=="UNKNOWN"
        if mode in ("C_hybrid","D_recovery"):
            assert engines[mode].tracks["target"].flow.seed_t==.5


def validate_masked_seed_isolation():
    image=np.zeros((112,206),np.uint8)
    first=np.array([24.,42.,66.,70.])
    second=np.array([105.,42.,147.,70.])
    for mode in MODES:
        engine=Engine(mode,2,CFG,PIXEL_SETTINGS)
        engine.update(0,image,rows([first]),[("first",first)])
        engine.update(.5,image,rows([second]),[("second",second)],seed_only=True)
        assert len(engine.refs)==1
        assert engine.tracks["second"].log[-1][2]=="DETECTION"
        if mode!="B_pixel":
            assert engine.tracks["first"].missed==0
            assert engine.tracks["first"].log[-1][2]=="UNKNOWN"

def run(out):
    cv.setNumThreads(2)
    validate_invariants()
    validate_masked_seed_isolation()
    sample=[(case,fps,test(case,fps,seed)) for fps in (2,5) for case in CASES for seed in (603,604,605)]
    totals,by_case={},{}
    for mode in MODES:
        rows_for_mode=[res[mode] for _,_,res in sample]
        got=sum(res[mode]["post_challenge_recovered"] for case,_,res in sample if case in CHALLENGES)
        wrong=sum(r["wrong_identity"] for r in rows_for_mode)
        totals[mode]={"challenge_clips":sum(case in CHALLENGES for case,_,_ in sample),
                      "recovered_clips":got,"wrong_merge_clips":wrong,"total_clips":len(sample),
                      "location_all_visible_emissions":stats([e for r in rows_for_mode for e in r["observed_error"]]),
                      "location_correct_observations":stats([e for r in rows_for_mode for e in r["correct_error"]]),
                      "location_common_correct_frames":stats([e for r in rows_for_mode for e in r["shared_correct_errors"]]),
                      **{k:sum(r[k] for r in rows_for_mode) for k in
                        ("correct_during_detector_gap","wrong_anchor_steps","unsupported_hidden_anchor_steps",
                         "correct_anchor_steps","detector_resumes")}}
        totals[mode]["recovery_rate"]=got/totals[mode]["challenge_clips"]
        totals[mode]["wrong_merge_rate"]=wrong/len(sample)
    for case in CASES:
        by_case[case]={}
        for mode in MODES:
            subset=[res[mode] for label,_,res in sample if label==case]
            by_case[case][mode]={key:sum(r[key] for r in subset) for key in
                        ("post_challenge_recovered","wrong_identity","wrong_anchor_steps",
                         "correct_anchor_steps","correct_during_detector_gap")}
    save(out,{"trials":len(sample),"position_error_unit":"synthetic image pixel",
              "confidence_scope":"known synthetic IDs only","totals":totals,"case_breakdown":by_case,
              "state_transition_checks":"passed"})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out)
