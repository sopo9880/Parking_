"""Local, non-destructive review of two frames from one fixed camera.

Run in an isolated research process. No IDs, global totals, DELETE or HOLD actions.
"""
import numpy as np
from layer import rects,report


def validate(old,now,seconds):
    if not isinstance(seconds,(int,float)) or isinstance(seconds,bool) or not 0<seconds<=1860:
        raise ValueError("expected a positive same-day gap of at most 31 minutes")
    for x in (old,now):
        if not (isinstance(x,np.ndarray) and x.dtype==np.uint8 and x.ndim==3
                and x.shape[2]==3 and min(x.shape[:2])>0):
            raise ValueError("expected a uint8 BGR image")
    if old.shape!=now.shape:
        raise ValueError("different sensor dimensions")


def load_detector():
    import torch
    from data_ds import HOME, PUB, read, fixed, sha, need, code
    from train_ds import setup, FILES
    from pyramid import Pyramid
    setup()
    proof=read(PUB/"fit-D.json")
    need(proof["code"]==code(*FILES) and read(PUB/"calibration.json")["chosen"]["D"]["cut"]==.5,
         "not the packaged detector")
    net=Pyramid()
    net.load_state_dict(torch.load(fixed(HOME/"D.pt",proof["weights"]),
                                  map_location="cpu",weights_only=True))
    net=net.to(device="cuda",memory_format=torch.channels_last).eval()
    return net


def inspect_pair(old,now,seconds,observed,model):
    """observed is a pair of original I box lists in native pixel xyxy, never manual slots."""
    validate(old,now,seconds)
    a,b=map(rects,observed)
    from pyramid import candidates
    return report(a,b,candidates(model,old),candidates(model,now),.50)


def smoke():
    from data_ds import (HOME,PUB,TEST,code,roster,read,fixed,put,sha,need,image)
    from collections import Counter,defaultdict
    checkpoint=read(PUB/"test-seal.json")
    bank=read(fixed(HOME/"test-private.json",checkpoint["private"]))
    detector=load_detector()
    out={}
    for k,group in roster().items():
        if k not in TEST:
            continue
        table=group["frames"]
        cams=defaultdict(list)
        for x,y in group["pairs"]:
            cams[table[x]["cam"]].append((x,y))
        record=Counter(cameras=len(cams),pairs=0,old_anchors=0,now_anchors=0,
                       estimated_links=0,unknown_endpoints=0)
        for pairs in cams.values():
            for x,y in (pairs[0],pairs[-1]):
                a,b=table[x],table[y]
                p,q=bank[a["pixel"]],bank[b["pixel"]]
                result=inspect_pair(image(a)[1],image(b)[1],b["sec"]-a["sec"],(p["I"],q["I"]),detector)
                ref=report(p["I"],q["I"],p["D"],q["D"],.50)
                need(result==ref, "camera replay differs")
                record["pairs"]+=1
                for side,packet in [("old",p),("now",q)]:
                    need(packet["I"]==result[side]["observed"],"modified original")
                    record[side+"_anchors"]+=len(packet["I"])
                    record["unknown_endpoints"]+=sum(v["state"]=="unknown" for v in result[side]["review"])
                record["estimated_links"]+=sum(v["state"]=="estimated_link" for v in result["now"]["review"])
        out[k]=record
    put("adapter.json",dict(groups=out,mismatch=0,code=code("review_ds.py","layer.py"),
                            seal=sha(PUB/"test-seal.json")))
    print(out)


if __name__=="__main__":
    smoke()
