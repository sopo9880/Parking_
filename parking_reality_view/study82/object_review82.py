"""Record sealed box-review inputs and categorize observable detection disagreements."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from detect82 import iou
from frames82 import VIEWS,frame_file,image_read,save
from score82 import hist_data


def tags(box,img):
    x,y,u,v=np.rint(box).astype(int)
    x,u=np.clip([x,u],0,480)
    y,v=np.clip([y,v],0,270)
    crop=img[y:v,x:u]
    if not crop.size:
        return []
    grey=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    signals=[]
    if v-y<16:
        signals.append("height_lt_16")
    if x<6 or u>474 or y<6 or v>264:
        signals.append("near_panel_boundary")
    if grey.mean()<50:
        signals.append("dark_patch")
    if grey.std()<18:
        signals.append("low_contrast_patch")
    if (grey>238).mean()>.17:
        signals.append("bright_patch")
    if cv.Laplacian(grey,cv.CV_32F).var()<45:
        signals.append("weak_image_edges")
    return signals


def main(root):
    data=hist_data([root/"sweep"])
    reference=data["v8m"][1]
    second=data["v26m"][1]
    primary=hist_data([root/"sweep"])["r81"][1]
    names=["height_lt_16","near_panel_boundary","dark_patch","low_contrast_patch","bright_patch","weak_image_edges",
           "near_another_box"]
    output={}
    tasks=[]
    for tile in VIEWS:
        count=defaultdict(int)
        for t in range(1300,2461,10):
            img=image_read(frame_file(root/"frames",t,"r77",tile))
            original=primary[tile][t]
            agreeing=[d for d in reference[tile][t] if any(iou(d["box"],q["box"])>=.5 for q in second[tile][t])]
            for i,d in enumerate(agreeing):
                signal=tags(d["box"],img)
                if any(iou(d["box"],q["box"])>.15 for j,q in enumerate(agreeing) if j!=i):
                    signal.append("near_another_box")
                linked=any(iou(d["box"],o["box"])>=.50 for o in original)
                count["pair_agreement"]+=1
                count["pair_agreement_without_r81_match"]+=not linked
                for marker in signal:
                    count[marker+"_total"]+=1
                    count[marker+"_without_r81_match"]+=not linked
            if t in range(1300,2461,80):
                # Deliberately omit predicted boxes and aggregate historical labels in the review inputs.
                tasks.append({"camera":tile,"frame":t,"image":str(frame_file(root/"frames",t,"native",tile)),
                    "review_status":"UNLABELED","vehicles":None})
        output[tile]=dict(count)
    save(root/"field-cause-proxies.json",{"definition":"Two native model box agreements, IoU >=0.5. No ground truth inferred.",
        "signals":names,"cameras":output,"unverified_causes":["actual occlusion","actual reflection","original CCTV resolution",
        "NMS removal truth","correct class","physical distance","actual parking and static-dwell identities",
        "video compression causation and detection at the object level"]})
    save(root/"evaluation-only-annotation-queue.json",{"schema":{"vehicles":"list of bbox, class, distance proxy, occlusion, entered/exited image; annotate visible vehicles only",
        "split":"existing repeated local recording, reserved for evaluation only. No displayed inference or aggregate labels.",
        "coordinate":"use exported native panel pixels","visibility":"record uncertain/partial separately"},"tasks":tasks})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
