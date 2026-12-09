"""Run frozen R76 heads on automatically learned crops as an isolated transfer probe."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from frames82 import VIEWS, save
from observe83 import checksum, load, stream

RULE=load(Path(__file__).with_name("protocol.json"))


def weights(freeze):
    validated=[]
    for file,expected in load(freeze)["model_hashes"].items():
        path=Path(file)
        if checksum(path)!=expected:
            raise ValueError("Unmatched legacy weight or calibration")
        validated.append(path)
    encoder=next(x for x in validated if x.name.startswith("resnet18"))
    external=next(x for x in validated if x.name=="best_head.pt")
    augmented=next(x for x in validated if x.name.startswith("best_") and x!=external)
    calibration=next(x for x in validated if x.suffix==".csv")
    with calibration.open(encoding="utf-8-sig",newline="") as file:
        temp={r["model"]:float(r["temperature"]) for r in csv.DictReader(file) if r["method"]=="temperature"}
    return encoder,[(p,temp[r]) for p,r in zip((external,augmented),("external_only","augmented"),strict=True)]


def run(a):
    start=perf_counter()
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    encoder,head_defs=weights(a.freeze)
    model=resnet18(weights=None)
    model.load_state_dict(torch.load(encoder,map_location="cpu",weights_only=True))
    model.fc=nn.Identity()
    model.eval()
    heads=[]
    for path,temp in head_defs:
        head=nn.Linear(512,1).eval()
        head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        heads.append((head,temp))
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    results={}
    for cam in VIEWS:
        rows={r["tick"]:r for r in stream(a.events/f"{cam}.jsonl") if r["tick"]%20==0 and
              any(l<=r["tick"]<h for l,h in RULE["evaluation_ticks"])}
        video=cv.VideoCapture(str(a.r83/"reality-view"/cam/"cctv.mp4"))
        sample=[]
        scores=Counter()
        snaps=[]
        from replay86 import graph_at
        for tick,props in graph_at(a.r84/"replay"/cam):
            snaps.append((tick,{r["space_id"]:r for r in props}))
        for t,r in rows.items():
            if not r["occupancy"]:
                continue
            video.set(cv.CAP_PROP_POS_FRAMES,t)
            ok,img=video.read()
            if not ok:
                raise OSError("Panel frame unavailable")
            geometry=max((k for k in snaps if k[0]<=t),key=lambda k:k[0])[1]
            for k,s in r["occupancy"].items():
                x,y=map(round,geometry[k]["center"])
                # Adapter to the normalized panel. Original camera crop scale is not assumed equivalent.
                part=img[max(0,y-40):y+40,max(0,x-40):x+40]
                if part.size==0:
                    continue
                crop=cv.cvtColor(cv.resize(part,(48,48),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
                sample.append((s["state"],crop))
        video.release()
        with torch.inference_mode():
            for k in range(0,len(sample),32):
                deck=sample[k:k+32]
                batch=torch.from_numpy(np.stack([r[1] for r in deck])).permute(0,3,1,2).float()/255
                f=model((F.interpolate(batch,size=(96,96),mode="bilinear",align_corners=False)-mean)/std)
                p=np.stack([(head(f).flatten()/temp).sigmoid().numpy() for head,temp in heads],axis=1)
                for record,probs in zip(deck,p,strict=True):
                    cls="both_high" if min(probs)>=.7 else "both_low" if max(probs)<=.3 else "mixed_or_mid"
                    scores[f"{record[0]}|{cls}"]+=1
        results[cam]={"tested_candidate_crops":len(sample),"score_bins":scores}
    save(a.out,{"panels":results,"encoder_sha256":checksum(encoder),"head_sha256":[checksum(p) for p,_ in head_defs],
          "crop_pipeline":"auto proposal centered 80px normalized panel crop, downsample 48px, ResNet18 96px; gray transfer, no calibrated ownership or operating promotion",
          "control":"Dedicated native R76 configured branch remains independent. Shared encoder means head agreement is not independent evidence.",
          "evaluated_accuracy":None,"elapsed_seconds":perf_counter()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("freeze","r83","r84","events","out"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
