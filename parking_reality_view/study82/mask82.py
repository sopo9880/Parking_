"""Check whether instance masks offer additional visible contact evidence."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from detect82 import ARMS,CLASSES,checkpoint,checksum,iou,load_model,percentile
from frames82 import DEMO,VIEWS,frame_file,image_read,save
from track import contact_proxy

def main(a):
    arm=next(x for x in ARMS if x.name=="v26m")
    model=load_model(arm,checkpoint(a,arm.model))
    output={}
    t0=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for tile in VIEWS:
        counters=defaultdict(int)
        offset=[]

        for t in range(DEMO,DEMO+20):
            image=image_read(frame_file(a.root/"frames",t,"native",tile))
            result=model.predict(image,device="cuda",imgsz=960,conf=.25,iou=.60,classes=CLASSES,
                                  quantize=16,retina_masks=True,verbose=False)[0]
            if result.masks is None:
                continue
            masks=result.masks.data.cpu().numpy().astype(bool)
            boxes=result.boxes.xyxy.cpu().numpy()
            h,w=image.shape[:2]
            for mask,b in zip(masks,boxes,strict=True):
                counters["detected_boxes"]+=1
                p=contact_proxy(mask,b,(h,w))
                if p is None:
                    counters["unusable_mask_contact"]+=1
                    continue
                counters["usable_mask_contact"]+=1
                distance=float(np.linalg.norm((np.asarray(p)-[(b[0]+b[2])/2,b[3]])*[480/w,270/h]))
                offset.append(distance)
            for (p,pm),(q,qm) in combinations(zip(boxes,masks),2):
                if iou(p,q)>.45:
                    counters["overlapping_box_pairs"]+=1
                    overlap=np.logical_and(pm,qm).sum()/max(1,np.logical_or(pm,qm).sum())
                    counters["box_pair_overlap_but_mask_IoU_lt_025"]+=int(overlap<.25)
        output[tile]={"counts":dict(counters),"mask_contact_vs_box_bottom_px_p50_p95_p99":percentile(offset) if offset else None}
    save(a.root/"seg_contact.json",{"checkpoint_sha256":checksum(checkpoint(a,arm.model)),"views":output,
         "frames_per_camera":20,"elapsed_seconds":perf_counter()-t0,"allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
         "meaning":"Visible mask evidence. Tire contact and separation truth are unverified."})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","weights","legacy"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
