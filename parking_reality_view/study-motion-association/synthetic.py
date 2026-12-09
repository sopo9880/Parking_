"""Known-identity synthetic motion stress cases, independently seeded."""
import cv2 as cv
import numpy as np

from prepare import Clip, down

SCENARIOS=("parallel_pass","crossing","occlusion_return","slow","stop_restart",
           "reversal","park_near_neighbor","camera_shift")


def body(image,box,texture):
    l,t,r,b=np.rint(box[:4]).astype(int)
    sample=cv.resize(texture,(max(1,r-l),max(1,b-t)),interpolation=cv.INTER_LINEAR)
    lo,hi=np.clip([l,r],0,864)
    top,bottom=np.clip([t,b],0,486)
    image[top:bottom,lo:hi]=sample[top-t:bottom-t,lo-l:hi-l]


def template(rng,shade,variant):
    image=np.full((36,84),shade,np.uint8)
    cv.rectangle(image,(14,3),(65,17),55+variant*19,-1)
    cv.rectangle(image,(20,7),(38,15),80+variant*9,-1)
    cv.circle(image,(18,28),8,35,-1)
    cv.circle(image,(64,28),8,35,-1)
    cv.rectangle(image,(2,15),(12,20),210,-1)
    cv.rectangle(image,(75,13),(82,19),198,-1)
    marks=rng.integers(0,84,size=(24,2))
    for x,y in marks:
        cv.circle(image,(int(x),int(y%36)),1,int(rng.integers(42,193)),-1)
    return image


def movement(s,t):
    if s=="slow":
        return 111+16*t,240+.8*t
    if s=="stop_restart":
        return 111+46*min(t,2.0)+46*max(t-3.8,0),247
    if s=="reversal":
        return 111+50*min(t,3.0)-42*max(t-3.0,0),247-2*t
    if s=="park_near_neighbor":
        u=min(t,4)
        return 111+44*u,235+20*np.sin(u*np.pi/8)
    if s=="crossing":
        return 103+53*t,257-13*t
    return 104+54*t,249+2*t


def generate(scenario,fps,seed):
    rng=np.random.default_rng(seed)
    background=cv.resize(rng.integers(72,141,(72,128),dtype=np.uint8),(864,486))
    for x in range(42,860,90):
        cv.line(background,(x,485),(int(x/4+282),125),155,3)
    target=template(rng,int(rng.integers(135,206)),1)
    other=target.copy() if scenario in {"parallel_pass","crossing","stop_restart"} else template(rng,174,0)
    frames,truth,visibility=[],[],[]
    end=7.4 if scenario=="slow" else 7.0
    for i in range(int(end*fps)+1):
        t=i/fps
        img=background.copy()
        x,y=movement(scenario,t)
        if scenario=="camera_shift" and t>=3:
            x+=22
            y+=8
            img=np.roll(img,(8,22),axis=(0,1))
        if scenario=="crossing":
            xx,yy=500-36*t,143+20*t
        elif scenario=="slow":
            xx,yy=189,221
        else:
            xx,yy=278,211
        if scenario=="camera_shift" and t>=3:
            xx+=22
            yy+=8
        box=lambda x,y,w,h,c:[x-w/2,y-h/2,x+w/2,y+h/2,c,2]
        moving=box(x,y,88,45,.84)
        rival=box(xx,yy,92,47,.89)
        body(img,rival,other)
        body(img,moving,target)
        hidden=(scenario=="occlusion_return" and 2.5<=t<=3.7)
        if hidden:
            cv.rectangle(img,(211,192),(324,289),112,-1)
        # Remove the target at scene exit with the neighbouring vehicle still observed.
        gone=scenario in {"parallel_pass","camera_shift"} and t>=5.15
        if gone:
            img=background.copy()
            body(img,rival,other)
        detections=[(rival,1)]
        if not hidden and not gone:
            if scenario=="crossing" and 3.5<=t<=4.15 and i%2:
                moving[4]=.21
            detections.append((moving,0))
        rng.shuffle(detections)
        all_boxes=[]
        for b,k in detections:
            b=np.array(b,float)
            b[:4]+=rng.normal(0,1.6,4)
            all_boxes.append(b)
        gray=down(np.uint8(np.clip(img.astype(float)+rng.normal(0,1.9,img.shape),0,255)))
        frames.append((t,np.asarray(all_boxes,np.float32),gray))
        truth.append({k:j for j,(_,k) in enumerate(detections)})
        visibility.append(not hidden and not gone)
    seeds={0:truth[0][0],1:truth[1][0]}
    return Clip(f"{scenario}-{fps}-{seed}",fps,frames,[]),seeds,truth,visibility


def cases():
    for scenario in SCENARIOS:
        for fps in (2,5):
            for seed in (2021,2027,2041,2053):
                yield scenario,generate(scenario,fps,seed)
