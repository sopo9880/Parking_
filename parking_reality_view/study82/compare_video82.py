"""Render all restoration inputs at matched times, with and without vehicle overlays."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

import basic82
from deliver82 import annotate,heading
from detect82 import ARMS,NEURAL,infer,load_model,normalized,variant
from frames82 import DEMO,VIEWS,frame_file,image_read
from playback import encode
from restore82 import NeuralRestore
from score82 import hist_data

MOVIE=("r81","native","contrast","glare","bicubic2","bicubic4","lanczos2","lanczos4","esr2","esr4",
       "swin4","basicvsr","temporal_denoise","temporal_sr","sahi_overlap","esr2_sahi")


def main(root,temporary):
    temporary.mkdir(parents=True,exist_ok=True)
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    records=hist_data([root/"sweep"])
    policies={a.name:a for a in ARMS}
    nets={k:NeuralRestore(root/"weights"/v) for k,v in NEURAL.items()}
    model=load_model(policies["n960"],root/"weights/yolov8n-seg.pt")
    basic=basic82.load(root/"mmagic",root/"weights/basicvsr_plusplus.pth")
    began=perf_counter()
    for idx,tile in enumerate(VIEWS):
        folder=temporary/tile
        folder.mkdir(exist_ok=True)
        paths=[folder/"all-restoration-working.mp4",folder/"all-detections-working.mp4"]
        writers=[cv.VideoWriter(str(p),cv.VideoWriter_fourcc(*"mp4v"),8,(1280,816)) for p in paths]
        if not all(w.isOpened() for w in writers):
            raise OSError("Could not open comparison video")
        try:
            for t in range(DEMO,DEMO+8):
                groups=[[],[]]
                cache={}
                for name in MOVIE:
                    if name=="basicvsr":
                        seq=[image_read(frame_file(root/"frames",i,"native",tile)) for i in range(t-3,t+1)]
                        im=basic82.restore(basic,seq)
                        found=normalized(infer(model,policies["n960"],[im])[0],im,"native",None)
                    else:
                        method=policies[name]
                        key=method.transform
                        if key not in cache:
                            cache[key]=variant(root/"frames",t,tile,key,nets.get(key))
                        im=cache[key]
                        found=records[name][1][tile][t]
                    text=f"{name} {t/2:.1f}s"
                    groups[0].append(cv.resize(heading(cv.resize(im,(480,270)),text),(320,204)))
                    groups[1].append(cv.resize(annotate(im,found,text),(320,204)))
                for writer,images in zip(writers,groups,strict=True):
                    combined=np.vstack([np.hstack(images[i:i+4]) for i in range(0,len(images),4)])
                    for _ in range(4):
                        writer.write(combined)
        finally:
            for w in writers:
                w.release()
        for src,name in zip(paths,("all-restoration.mp4","all-detections.mp4"),strict=True):
            encode(src,folder/name)
            src.unlink()
        sofar=perf_counter()-began
        print(f"{tile} | video stage {sofar:.1f}s | remaining estimate {sofar*(2-idx)/(idx+1):.1f}s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("temporary",type=Path)
    main(**vars(p.parse_args()))
