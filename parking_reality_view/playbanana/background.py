"""Two-pass masked temporal background, local capture proxies only."""
import os,json,time
from pathlib import Path
import cv2 as cv
import numpy as np

root=Path(os.environ['LOCALAPPDATA'])
out=root/'ParkingBanana'
out.mkdir(exist_ok=True)
views=['top_left','bottom_left','bottom_right']
media=root/'ParkingHumanValidation/media'
old=root/'ParkingRealityView78/analysis'
cv.setNumThreads(2)

def collect(name,idx,boxes):
    start=time.perf_counter()
    shape=(270,480)
    hits=np.zeros(shape,np.uint16)
    previous=None
    mean=np.zeros((*shape,3),np.float32)
    best=np.full(shape,np.inf)
    bg=np.zeros_like(mean,np.uint8)
    source=np.full(shape,-1,np.int16)
    for pass_id in range(2):
        video=cv.VideoCapture(str(media/(name+'.mp4')))
        previous=None
        samples=[]
        for i in range(2461):
            ok,image=video.read()
            assert ok
            image=cv.resize(image,(480,270),interpolation=cv.INTER_AREA)
            gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
            mask=np.zeros(shape,np.uint8)
            rects=[]
            for box in boxes[i*5][idx]:
                a,b,c,d=np.rint(np.array(box[:4])/1.8).astype(int)
                cv.rectangle(mask,(a-3,b-3),(c+3,d+3),1,-1)
                rects.append([int(a),int(b),int(c),int(d)])
            samples.append(rects)
            motion=np.zeros(shape,np.uint8) if previous is None else cv.absdiff(gray,previous)
            previous=gray
            good=(mask==0)&(gray>38)&(gray<238)&(cv.blur(motion,(5,5))<9)
            if pass_id==0:
                hits+=good
                cv.accumulate(image,mean,mask=good.astype(np.uint8))
            else:
                score=cv.cvtColor(cv.absdiff(image,center),cv.COLOR_BGR2GRAY).astype(float)+motion
                take=good&(score<best)
                cv.copyTo(image,take.astype(np.uint8),bg)
                best[take]=score[take]
                source[take]=i
        video.release()
        if pass_id==0:
            center=(mean/np.maximum(hits[...,None],1)).astype(np.uint8)
    support=hits>=5
    bg[~support]=0
    source[~support]=-1
    cv.imwrite(str(out/(name+'-background.png')),bg)
    np.savez_compressed(out/(name+'-support.npz'),source=source,hits=hits)
    (out/(name+'-boxes.json')).write_text(json.dumps(samples))
    print(name,support.mean(),time.perf_counter()-start,flush=True)

if __name__=='__main__':
    boxes=dict(json.loads(x) for x in (root/'ParkingMovingCount/aisle/detections.jsonl').read_text().splitlines())
    for idx,name in enumerate(views):
        collect(name,idx,boxes)
