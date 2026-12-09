"""Run the frozen detector on only the new KITTI split and seal local inputs."""
import argparse
from pathlib import Path
from hashlib import file_digest,sha256
from time import perf_counter

import cv2 as cv

from audit import HERE,read,save

EXPECTED_WEIGHTS="5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"
SIZE=(864,486)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def prepare(images,labels,weights,out):
    from ultralytics import YOLO, __version__
    started=perf_counter()
    config=read(HERE/"public_protocol.json")
    if digest(weights)!=EXPECTED_WEIGHTS:
        raise ValueError("Detector differs from frozen weights")
    seal=read(images/"seal.json")
    ordered=[f"{seq}-{at:06}.png" for seq,a,b in config["windows"]
             for at in range(a,b+1,config["frame_stride"])]
    if set(ordered)!=seal["images"].keys():
        raise ValueError("Unexpected images in the preregistered split")
    model=YOLO(str(weights))
    rows=[]
    for offset in range(0,len(ordered),4):
        batch=ordered[offset:offset+4]
        tensors=[]
        for name in batch:
            raw=images/name
            if digest(raw)!=seal["images"][name]:
                raise ValueError(f"Corrupt dataset member {name}")
            pixels=cv.imread(str(raw),cv.IMREAD_COLOR)
            if pixels is None:
                raise OSError(raw)
            tensors.append(cv.resize(pixels,SIZE))
        boxes=model.predict(tensors,device=0,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],
                            quantize=16,verbose=False)
        for k,frame in enumerate(batch):
            rows.append((frame,boxes[k].boxes.data.cpu().numpy()[:,:6].tolist()))
    save(out,{"rows":rows,"label_sha256":digest(labels),"image_seal_sha256":digest(images/"seal.json"),
              "weights_sha256":EXPECTED_WEIGHTS,"ultralytics":__version__,"archive_etag":seal["etag"],
              "protocol_sha256":sha256((HERE/"public_protocol.json").read_text(encoding="utf-8").encode()).hexdigest(),
              "seconds":round(perf_counter()-started,3)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("images","labels","weights","out"):
        cli.add_argument(name,type=Path)
    prepare(**vars(cli.parse_args()))
