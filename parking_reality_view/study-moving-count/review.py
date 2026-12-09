"""Create ordered evidence sheets from only the 2 Hz pixel survey."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from survey import CAMS,COUNT,card,group_cards,save


def ordered(source,start,end,step,width,height,columns):
    result=[]
    for tick in range(start,end+1,step):
        source.set(cv.CAP_PROP_POS_FRAMES,tick)
        ok,frame=source.read()
        if not ok:
            raise OSError(f"Missing survey frame {tick}")
        result.append(card(frame,tick,(width,height)))
    return group_cards(result,columns)


def run(root,windows):
    evidence= root/"review"
    evidence.mkdir(exist_ok=True)
    by_frame=json.loads((root/"pixel-audit.json").read_bytes())["image_change"]
    # Time axis is chronological, with 2 px per half-second source sample.
    overview=[]
    for cam in CAMS:
        a=np.asarray(by_frame[cam])
        for start in range(0,COUNT,615):
            portion=a[start:start+615]
            chart=np.full((72,1230,3),20,np.uint8)
            px=np.sqrt(portion/max(1,a.max()))*48
            for j,v in enumerate(px):
                cv.line(chart,(2*j,53),(2*j,53-int(v)),(99,220,198),2)
            for j in range(0,len(portion),60):
                cv.putText(chart,str((start+j)/2),(2*j,67),cv.FONT_HERSHEY_SIMPLEX,.34,(235,235,235),1)
            cv.putText(chart,cam,(7,13),cv.FONT_HERSHEY_SIMPLEX,.36,(230,230,230),1)
            overview.append(chart)
    save(evidence/"all-ticks-energy.png",np.vstack(overview))
    for cam in CAMS:
        source=cv.VideoCapture(str(root/"panels"/f"{cam}.mp4"))
        save(evidence/f"{cam}-survey.png",ordered(source,0,COUNT-1,20,109,61,12))
        save(evidence/f"{cam}-late-static.png",ordered(source,400*2,770*2,10,150,84,8))
        for camera,start,end,step in json.loads(windows.read_bytes()):
            if camera!=cam:
                continue
            first,last=int(start*2),int(end*2)
            for offset in range(first,last+1,step*48):
                stop=min(last,offset+step*47)
                save(evidence/f"{cam}-{offset/2:g}.png",ordered(source,offset,stop,step,176,99,6))
        source.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("windows",type=Path)
    run(**vars(p.parse_args()))
