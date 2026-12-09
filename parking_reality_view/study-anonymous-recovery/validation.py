"""Build and seal an independent deterministic source/annotation manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"study-crossing-recovery"))
from benchmark import draw_clipped, motion, texture
from archive import read,save

RECIPE_PATH=HERE/"validation_recipe.json"
PROTOCOL_PATH=HERE/"protocol.json"


def position(before,speed,turn,elapsed,pivot,bounce):
    if elapsed<0 or bounce:
        return pivot+motion(before,speed)*(-abs(elapsed))
    # A smooth heading change for 0.65 seconds followed by the new heading.
    end=min(.65,elapsed)
    samples=(np.arange(8)+.5)/8*end
    average=np.mean([motion(before+turn*(t/.65),speed) for t in samples],axis=0)
    return pivot+end*average+max(0.,elapsed-.65)*motion(before+turn,speed)


def clip(profile,fps,seed,recipe):
    rng=np.random.default_rng(seed)
    background=rng.integers(44,67,(214,302),dtype=np.uint8)
    first=texture(rng,30,43)
    different=texture(rng,30,43)
    blend=profile["blend"]
    rival=cv.resize(np.rint(first*blend+different*(1.-blend)).astype(np.uint8),
                    (round(43*profile["scale"]),round(30*profile["scale"])),interpolation=cv.INTER_LINEAR)
    pivot=np.array([151.,106.])
    anchor=30//fps
    length=round(recipe["end_s"]*30)
    fps_ticks=sorted(set(range(0,length+1,2))|set(range(0,length+1,anchor)))
    for tick in fps_ticks:
        t=tick/30
        elapsed=t-recipe["meeting_s"]
        a=position(profile["a"],profile["sa"],profile["turnA"],elapsed,pivot,profile.get("bounce",False))
        b=position(profile["b"],profile["sb"],profile["turnB"],elapsed,pivot,profile.get("bounce",False))
        frame=background.copy()
        first_box=draw_clipped(frame,first,a)
        second_box=draw_clipped(frame,rival,b)
        blocked=abs(elapsed)<profile["blind"]/2
        hidden=np.maximum(0,np.minimum(first_box[2:],second_box[2:])-
                          np.maximum(first_box[:2],second_box[:2])).prod()>.53*np.prod(first_box[2:]-first_box[:2])
        if blocked:
            frame=background.copy()
            frame[63:151,96:204]=75
        vis=(not (blocked or hidden),not blocked)
        detections=None if tick%anchor else sorted([box.tolist() for box,ok in zip((first_box,second_box),vis)
                                                   if ok and box[2]-box[0]>10])
        yield t,frame,detections,(first_box,second_box),vis


def manifest():
    recipe=read(RECIPE_PATH)
    rows=[]
    cv.setNumThreads(2)
    for profile in recipe["profiles"]:
        for fps in recipe["fps"]:
            for seed in recipe["seeds"]:
                pixels,inputs,truth=sha256(),sha256(),sha256()
                count=0
                for t,img,dets,boxes,vis in clip(profile,fps,seed,recipe):
                    pixels.update(img.tobytes())
                    inputs.update(json.dumps((t,dets),separators=(",",":")).encode("ascii"))
                    truth.update(json.dumps(([b.tolist() for b in boxes],vis),separators=(",",":")).encode("ascii"))
                    count+=1
                rows.append({"profile":profile["name"],"fps":fps,"seed":seed,"frames":count,
                             "pixels":pixels.hexdigest(),"detections":inputs.hexdigest(),"truth":truth.hexdigest()})
    return {"recipe_sha256":sha256(RECIPE_PATH.read_text(encoding="utf-8").encode()).hexdigest(),
            "protocol_sha256":sha256(PROTOCOL_PATH.read_text(encoding="utf-8").encode()).hexdigest(),
            "opencv":cv.__version__,"numpy":np.__version__,"clips":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal",type=Path)
    args=parser.parse_args()
    if args.seal.exists():
        raise FileExistsError("Validation seal is already frozen")
    save(args.seal,manifest())
