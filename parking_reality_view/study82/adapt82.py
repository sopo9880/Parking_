"""Small public-only vehicle adaptation pilot, disjoint from all reported test images."""
import argparse
import os
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np
from ultralytics import YOLO

from public82 import annotations,degradation,metrics,TEST_STEMS
from frames82 import image_read,save


def run(a):
    os.environ["YOLO_OFFLINE"]="true"
    if len(list(a.train.glob("*.png")))!=40:
        raise ValueError("Expected public train identities 200–239")
    out=a.output
    out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(a.labels) as labels:
        for split,ids in (("train",range(200,236)),("val",range(236,240))):
            images=out/"images"/split
            targets=out/"labels"/split
            images.mkdir(parents=True)
            targets.mkdir(parents=True)
            for i in ids:
                stem=f"{i:06}"
                if stem in TEST_STEMS:
                    raise RuntimeError("Test partition contamination")
                image=image_read(a.train/f"{stem}.png")
                h,w=image.shape[:2]
                im=degradation(image)
                ok,encoded=cv.imencode(".png",im)
                if not ok:
                    raise RuntimeError(f"Unable to encode image {stem}")
                encoded.tofile(images/f"{stem}.png")
                truth,_=annotations(labels,stem)
                normal=[]
                for ((x,y,u,v),_,_) in truth:
                    x,u=np.clip([x,u],0,w)
                    y,v=np.clip([y,v],0,h)
                    if u>x and v>y:
                        normal.append(f"0 {(x+u)/2/w} {(y+v)/2/h} {(u-x)/w} {(v-y)/h}")
                (targets/f"{stem}.txt").write_text("\n".join(normal),encoding="utf-8")
    data=out/"dataset.yaml"
    data.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n",encoding="utf-8")
    base=YOLO(str(a.weights))
    trained=YOLO(str(a.weights))
    trained.train(data=str(data),imgsz=640,epochs=4,batch=8,device=0,workers=0,seed=82,
                  optimizer="AdamW",lr0=.0005,freeze=10,mosaic=0,mixup=0,amp=False,
                  plots=False,project=str(out),name="trial",exist_ok=True,verbose=False)
    adapted=YOLO(str(out/"trial/weights/last.pt"))
    all_results={}
    with zipfile.ZipFile(a.labels) as label:
        for name,model in (("source",base),("adapted",adapted)):
            records=[]
            for stem in sorted(TEST_STEMS):
                clean=image_read(a.test/f"{stem}.png")
                small=degradation(clean)
                cfg={"device":"cuda","imgsz":640,"conf":.01,"iou":.6,"quantize":16,"verbose":False,
                     "classes":[0] if name=="adapted" else [1,2,3,5,7]}
                pred=model.predict(small,**cfg)[0].boxes.data.cpu().float().numpy()
                ratio=np.array([clean.shape[1]/small.shape[1],clean.shape[0]/small.shape[0]]*2)
                parsed=[{"score":float(d[4]),"box":(d[:4]*ratio).tolist()} for d in pred]
                gt,ignored=annotations(label,stem)
                records.append((gt,ignored,parsed))
            all_results[name]=metrics(records)
    save(out/"metrics.json",{"train":36,"training_validation":4,"test":24,"epochs":4,
        "used_local_parking_labels":False,"source_checkpoint":a.weights.name,"metrics":all_results})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("train","test","labels","weights","output"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
