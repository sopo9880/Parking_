"""Measure same-time pixel evidence in unresolved and comparison windows."""
import argparse
from pathlib import Path
from bisect import bisect_left,bisect_right
from time import perf_counter

import cv2 as cv

from cases import cases,times,CAMS
from native_frames import decode, native_archive, verified_partial
from source import Source,save,digest,read
from pixels import roi,contexts

HERE=Path(__file__).resolve().parent


def run(root,prior,video,monitor,output,native_archive_dir=None,reuse_partial_dir=None):
    cv.setNumThreads(2)
    start=perf_counter()
    file=prior/"inference-local.json"
    if digest(file)!=read(prior/"seal.json")["sha256"]:
        raise ValueError("Sealed stage-seven input changed")
    prior_data=read(file)
    source=Source(root)
    if source.fingerprint!=prior_data["input"]:
        raise ValueError("Detector and image input changed")
    cfg=read(HERE/"protocol.json")
    study=cases(prior_data,root)
    available=sorted(int(p.stem.split("-")[-1])/2 for p in native_archive_dir.glob("top_left-*.png")) if native_archive_dir else []
    def bracketing(t):
        if not available:
            return times(t,cfg["before_offsets_s"]),times(t,cfg["after_offsets_s"])
        i,j=bisect_left(available,t),bisect_right(available,t)
        return available[max(0,i-3):i],available[j:j+3]
    ticks=set()
    for case in study:
        planned=[]
        for name,t,move in case["anchors"]:
            tick=round(round(t*5)/5,1)
            before,after=bracketing(tick)
            shift=tick+cfg["context_shift_s"]
            wrong_before,wrong_after=bracketing(shift)
            planned.append((name,tick,move,before,after,wrong_before,wrong_after))
            ticks.update(before+after+wrong_before+wrong_after)
        case["planned"]=planned
    output.mkdir(parents=True,exist_ok=True)
    if reuse_partial_dir:
        panels,keys,media=verified_partial(reuse_partial_dir,source,sorted(ticks),root/"aisle"/"ffmpeg.log")
    elif native_archive_dir:
        panels,keys,media=native_archive(native_archive_dir,source,sorted(ticks),output)
    else:
        panels,keys,media=decode(video,monitor,source,sorted(ticks),output,root/"aisle"/"ffmpeg.log")
    print(f"Verified source and archived gray at {media['raw_frames']} timestamps",flush=True)
    records=[]
    for case in study:
        comparisons=[]
        for name,t,move,before,after,wrong_before,wrong_after in case["planned"]:
            rectangle,focus=roi(move,name=="last_observed",cfg["expanded_roi_box_padding"])
            camera=move["camera"] if move else None
            by_cam={}
            for cam in CAMS:
                box,inner=(rectangle,focus) if cam==camera else ((0,0,864,486),None)
                actual=contexts(source,panels,keys,cam,before,after,box,inner,cfg)
                shifted=contexts(source,panels,keys,cam,wrong_before,wrong_after,box,inner,cfg) if cam!=camera else None
                by_cam[cam]={"current":actual,"shifted":shifted}
            comparisons.append({"phase":name,"tick":t,"target_camera":camera,"camera_inputs":by_cam,
                                "before":before,"after":after,"shift_before":wrong_before,"shift_after":wrong_after})
        records.append({"case":case["case"],"group":case["group"],"balance":case["balance"],
                        "cameras_from_work_note":case.get("cameras",[]),"comparisons":comparisons})
    target=output/"audit-local.json"
    save(target,{"media":media,"input":source.fingerprint,"stage7":digest(file),"protocol":cfg,"records":records,"local_panels":str(reuse_partial_dir/"panels-local.npy") if reuse_partial_dir else None,
                 "verified_indices":{str(k):v for k,v in keys.items()} if reuse_partial_dir else None})
    save(output/"seal.json",{"sha256":digest(target),"elapsed_s":round(perf_counter()-start,3)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","prior","video","monitor","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--native-archive-dir",type=Path)
    parser.add_argument("--reuse-partial-dir",type=Path)
    run(**vars(parser.parse_args()))
