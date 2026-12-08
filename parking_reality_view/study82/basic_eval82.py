"""Evaluate the frozen BasicVSR++ matched on-site sample and public-style selectivity."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from detect82 import Arm, infer, load_model,normalized
from frames82 import VIEWS,image_read,save
from score82 import hist_data


def run(a):
    out=a.root/"basic-eval"
    out.mkdir(exist_ok=True)
    arm=Arm("basicvsr",imgsz=960)
    model=load_model(arm,a.root/"weights/yolov8n-seg.pt")
    hits=defaultdict(dict)
    old=hist_data([a.root/"sweep"])["r81"][1]
    details={}
    for tile in VIEWS:
        ticks=sorted(int(x.stem.rsplit("-",1)[1]) for x in (a.root/"basic-final").glob(f"{tile}-*.png"))
        for t in ticks:
            image=image_read(a.root/"basic-final"/f"{tile}-{t}.png")
            hits[tile][t]=normalized(infer(model,arm,[image])[0],image,"native",None)
        details[tile]=[{"frame":t,"basic":len(hits[tile][t]),"source_r81":len(old[tile][t])} for t in ticks]
    save(out/"metrics.json",{"restoration":json.loads((a.root/"basic-final/restore.json").read_bytes()),
                            "camera_comparison":details,"detections":hits,
                            "historical_count_claim":None,"sampling":"4 selected timestamps, 3 CCTV; causal 4 frames"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args())
