"""Run every causal observation up to each release; Work files are never opened."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv

from source import Source,CLOCK,read,save,digest
from adjudicate import Decisions

HERE=Path(__file__).resolve().parent


def run(root,out,stop_after=None):
    cv.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(HERE/"protocol.json")
    start=perf_counter()
    source=Source(root)
    config={"input":source.fingerprint,"protocol_sha256":digest(HERE/"protocol.json"),
            "code":{name:digest(HERE/name) for name in ("run.py","source.py","adjudicate.py")}}
    file=out/"checkpoint.json"
    saved=read(file) if file.exists() else None
    if saved and saved["config"]!=config:
        raise ValueError("Checkpoint belongs to different frozen inputs or software")
    resumes=saved["resumes"]+1 if saved else 0
    dense_file=out/"dense-packets-local.json"
    if dense_file.exists():
        dense=read(dense_file)
        if dense["config"]!=config:
            raise ValueError("Motion packet archive changed")
    else:
        dense={"config":config,"fps":{str(fps):source.packets(fps) for fps in (2,5)}}
        save(dense_file,dense)
    signal={int(t):row for t,row in dense["fps"]["5"].items()}
    instance=Decisions(source,signal,cfg,saved["state"] if saved else None)
    for end in CLOCK:
        if end<=instance.state["cursor"]:
            continue
        instance.step(end)
        save(file,{"config":config,"state":instance.state,"resumes":resumes})
        if end%180==0 or end==1230:
            print(f"{end}s: " + " ".join(f"{k}={len(instance.state[k])}" for k in "CDEF"),flush=True)
        if stop_after is not None and end==stop_after and end<1230:
            return
    if len(instance.state["packet_log"])!=247 or instance.state["cursor"]!=1230:
        raise ValueError("Decision replay incomplete")
    dst=out/"inference-local.json"
    save(dst,{"state":instance.state,"candidates":source.candidates,"config":config,
              "frame_input_counts":{k:sum(x["top_left"]["frames"] for x in v.values())
                                   for k,v in dense["fps"].items()}})
    save(out/"seal.json",{"sha256":digest(dst),"dense_sha256":digest(dense_file),"resumes":resumes,
                          "elapsed_this_run_s":round(perf_counter()-start,3)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--stop-after",type=int)
    run(**vars(cli.parse_args()))
