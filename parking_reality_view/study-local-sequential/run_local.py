"""Replay only the historical Work packet clock, not the Work decisions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil

from packet_engine import CAMS,Recorder,read,save,digest,packet_clock

HERE=Path(__file__).resolve().parent


def run(archive,out,stop_after=None):
    out.mkdir(parents=True,exist_ok=True)
    settings=read(HERE/"protocol.json")
    frozen=read(archive/"integration"/"field-seal.json")["frozen_input_files"]
    used=("capture.json","detections.jsonl","gray.npy")
    actual={name:digest(archive/name) for name in used}
    if actual!={name:frozen[name] for name in used}:
        raise ValueError("Archived detector or image cache changed")
    config={"inputs":actual,"protocol":digest(HERE/"protocol.json"),"code":{
        f:digest(HERE/f) for f in ("packet_engine.py","run_local.py")}}
    path=out/"checkpoint.json"
    checkpoint=read(path) if path.exists() else None
    if checkpoint is not None and checkpoint["config"]!=config:
        raise ValueError("Checkpoint cannot be restored with changed inputs or code")
    state=Recorder(settings,checkpoint["state"] if checkpoint else None)
    source={tick:(i,boxes) for i,(tick,boxes) in enumerate(
        json.loads(line) for line in (archive/"detections.jsonl").read_text(encoding="utf-8").splitlines())}
    gray=np.load(archive/"gray.npy",mmap_mode="r")
    if len(gray)!=len(source):
        raise ValueError("Missing observation cache samples")
    cv.setNumThreads(2)
    started=perf_counter()
    resuming=(checkpoint["resumes"]+1) if checkpoint else 0
    compute=checkpoint["compute_s"] if checkpoint else []
    previous=state.s["last_frame"]

    for end,frames in packet_clock():
        if end<=state.s["packet"]:
            continue
        decoded=[]
        before=perf_counter()
        for t in frames:
            i,views=source[10*t]
            old=gray[source[10*previous][0]] if previous is not None else (None,)*3
            decoded.append((t,[(np.asarray(rows,dtype=float).reshape(-1,6),gray[i,cam],old[cam])
                              for cam,rows in enumerate(views)]))
            previous=t
        state.packet(end,decoded)
        compute.append(perf_counter()-before)
        save(path,{"config":config,"state":state.s,"resumes":resuming,"compute_s":compute})
        if end%180==0 or end==1230:
            print(f"{end}s: {len(state.s['events'])} motion episodes, {len(state.s['ledger'])} ledger rows",flush=True)
        if stop_after is not None and end==stop_after and end<1230:
            return
    if len(state.s["clock"])!=247 or state.s["packet"]!=1230:
        raise ValueError("Replay incomplete")
    result=out/"local-inference.json"
    save(result,{"state":state.s,"schedule":{str(end):seq for end,seq in packet_clock()},"config":config})
    save(out/"local-seal.json",{"sha256":digest(result),"resumes":resuming,
        "packet_timing_ms":(np.percentile(compute,[50,95,99])*1000).tolist(),
        "computation_total_s":sum(compute),"wall_s_this_invocation":perf_counter()-started,
        "rss_end_mib":psutil.Process().memory_info().rss/2**20})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--stop-after",type=int)
    run(**vars(cli.parse_args()))
