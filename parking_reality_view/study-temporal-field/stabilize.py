"""Second field iteration: causal detector persistence after measuring count jitter."""
import argparse
from collections import deque
from pathlib import Path
from statistics import median

from run_field import CAMS, Archive, read, save, digest


def stabilize(archive,inference,out):
    signature=read(inference.with_name("inference-seal.json"))
    if signature["sha256"]!=digest(inference):
        raise ValueError("Inference seal mismatch")
    source=read(inference)
    times=source["times"]
    cfg={"median_window_s":3.,"persistence_s":3.,"movement_witness_s":8.,
         "basis":"Reject short detector variation; compare separately with causal local motion support."}
    outcome={}
    for key,result in source["fps"].items():
        fps=int(key)
        cached=Archive(archive,fps)
        arm=result["modes"]["temporal"]
        episodes=sorted(r["available_s"] for r in arm["tracks"] if r["available_s"]<=1230)
        index=0
        recent_witness=None
        window=[deque() for _ in CAMS]
        sums={"median_absolute":[],"seed18_median":[],"seed18_motion_persistence":[]}
        initial=sum(map(len,cached.rows[0][2]))
        accepted=initial
        candidate=None
        appeared=None
        published=[]
        for t,_,boxes in cached.rows:
            while index<len(episodes) and episodes[index]<=t:
                recent_witness=episodes[index]
                index+=1
            for rows,values in zip(boxes,window,strict=True):
                values.append((t,len(rows)))
                while t-values[0][0]>cfg["median_window_s"]:
                    values.popleft()
            stabilized=sum(int(median([n for _,n in values])+.5) for values in window)
            if stabilized!=candidate:
                candidate=stabilized
                appeared=t
            if (candidate!=accepted and t-appeared>=cfg["persistence_s"] and recent_witness is not None
                and 0 <= t-recent_witness <= cfg["movement_witness_s"]):
                published.append({"time":t,"first_candidate":appeared,"delta":candidate-accepted})
                accepted=candidate
            if t in times:
                sums["median_absolute"].append(stabilized)
                sums["seed18_median"].append(18+stabilized-initial)
                sums["seed18_motion_persistence"].append(18+accepted-initial)
        assert all(len(arr)==len(times) for arr in sums.values())
        outcome[key]={"predictions":sums,"conditional_changes":published}
    save(out,{"fps":outcome,"settings":cfg,"base_seal":signature["sha256"],"times":times})
    save(out.with_name("stability-seal.json"),{"sha256":digest(out)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","inference","out"):
        cli.add_argument(k,type=Path)
    stabilize(**vars(cli.parse_args()))
