"""Compare actual dense and motion-triggered segmentation on label-free native windows."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from fast import camera_frames
from field import save
from frames82 import INDICES, geometry, panel_quads
from masks import predictor,yolo
from seal import read,sha


def run(a):
    motion=a.root/"motion"
    bins=read(motion/"bins.json")["10"]
    raw=read(motion/"triggers.json")
    by_tick={(tick,camera) for tick,camera,_ in raw}
    candidates=[(n*10+2,sum(u[0]+u[2] for u in r["signal_means"])) for n,r in enumerate(bins)]
    pick=[]
    for high in (True,False):
        count=0
        for s,v in sorted(candidates,key=lambda x:(x[1],-x[0]),reverse=high):
            if all(abs(s-t)>=75 for t in pick):
                pick.append(s)
                count+=1
                if count==3:
                    break
    if len(pick)!=6:
        raise ValueError("Expected six unlabeled windows")
    grid=np.asarray(read(a.monitor)["monitor_grid"]["grid_xy"])
    rect=[geometry(panel_quads(grid)[i])[:2] for i in INDICES]
    model,digest=predictor(a.weights)
    a.out.mkdir(exist_ok=True,parents=True)
    perf=[]
    torch.cuda.reset_peak_memory_stats()
    for s in sorted(pick):
        deck=[[cv.warpPerspective(im,M,d) for M,d in rect] for im in camera_frames(a.video,s)]
        dense=[]
        ms=perf_counter()
        for triple in deck:
            dense.append(list(yolo(model,triple)))
        torch.cuda.synchronize()
        t_dense=(perf_counter()-ms)*1000
        sparse={}
        keep=np.full(3,-40,dtype=int)
        ms=perf_counter()
        for k,images in enumerate(deck):
            selected=[c for c in range(3) if k==0 or ((s*10+k,c) in by_tick and k-keep[c]>=4)]
            if selected:
                for c,mask in zip(selected,yolo(model,[images[c] for c in selected]),strict=True):
                    sparse[(k,c)]=mask
                    keep[c]=k
        torch.cuda.synchronize()
        t_sparse=(perf_counter()-ms)*1000
        diffs=[]
        missed=late=total=0
        for k in range(1,len(deck)):
            for j in range(3):
                if np.count_nonzero(dense[k][j]!=dense[k-1][j])<80:
                    continue
                total+=1
                if (k,j) not in sparse:
                    missed+=1
                    late+=any((k+t,j) in sparse for t in (1,2,3,4,5))
        for (k,c),m in sparse.items():
            union=np.count_nonzero(m|dense[k][c])
            if union:
                diffs.append(np.count_nonzero(m&dense[k][c])/union)
        perf.append({"dense_panel_inferences":len(deck)*3,"triggered_panel_inferences":len(sparse),
            "dense_yolo_wall_ms":t_dense,"triggered_yolo_wall_ms":t_sparse,"candidate_mask_shift_ticks":total,
            "shift_ticks_without_on_tick_trigger":missed,"skipped_shifts_with_trigger_in_next_half_second":late,
            "matched_sparse_vs_dense_mask_iou_median":float(np.median(diffs)) if diffs else None})
    save(a.out/"metrics.json",{"windows":len(perf),"weighted_total":{"dense":sum(x["dense_panel_inferences"] for x in perf),
         "sparse":sum(x["triggered_panel_inferences"] for x in perf),"mask_shift_ticks":sum(x["candidate_mask_shift_ticks"] for x in perf),
         "missed_same_tick":sum(x["shift_ticks_without_on_tick_trigger"] for x in perf),
         "next_half_second":sum(x["skipped_shifts_with_trigger_in_next_half_second"] for x in perf)},
         "windows_without_timestamps":perf,"peak_cuda_mib":torch.cuda.max_memory_allocated()/2**20,"weight_sha256":digest,
         "trigger_signal_sha256":sha(motion/"triggers.json"),
         "scope":"Dense vs image-triggered actual 10 Hz re-inference on identical pixels. A substantial model mask change is a model proxy. Not validated vehicle-event recall. Detector calls only latency; excludes optical trigger cost."})
    save(a.out/"sample-windows-local.json",sorted(pick))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","video","monitor","weights","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
