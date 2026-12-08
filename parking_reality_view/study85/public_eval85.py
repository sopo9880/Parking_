"""Evaluate appearance on KITTI's independently labeled stereo pairs and temporal probes."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np
from sklearn.metrics import average_precision_score

from associate85 import Q, choices
from features85 import Features, crop, norm
from frames82 import save
from public_fetch85 import SEQ
from score85 import errors


def projected(parts, camera):
    height,width,length,x,y,z,yaw=map(float,parts[10:17])
    sn,cs=np.sin(yaw),np.cos(yaw)
    rotation=np.array([[cs,0,sn],[0,1,0],[-sn,0,cs]])
    pts=np.array(list(product([-length/2,length/2],[0,-height],[-width/2,width/2])))@rotation.T+[x,y,z]
    p=np.c_[pts,np.ones(len(pts))]@camera.T
    if np.min(p[:,2])<=0:
        return None
    xy=p[:,:2]/p[:,2,None]
    return np.r_[xy.min(axis=0),xy.max(axis=0)]


def weather(image):
    h,w=image.shape[:2]
    tiny=cv.resize(image,(max(2,w//3),max(2,h//3)),interpolation=cv.INTER_AREA)
    panel=cv.resize(tiny,(w,h),interpolation=cv.INTER_LINEAR)
    shift=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),
        np.float32([[0,0],[w-1,1],[w-2,h-1],[2,h-2]]))
    panel=cv.warpPerspective(panel,shift,(w,h),borderMode=cv.BORDER_REFLECT_101)
    panel=cv.GaussianBlur(panel,(3,3),.8)
    mask=np.maximum(0.,.22-np.abs(np.linspace(-.5,.5,w)-.23)*2)
    panel=np.uint8(np.clip(panel*(1-mask[None,:,None])+235*mask[None,:,None],0,255))
    ok,encoded=cv.imencode(".jpg",panel,[cv.IMWRITE_JPEG_QUALITY,35])
    return cv.imdecode(encoded,cv.IMREAD_COLOR) if ok else panel


def dataset(root):
    images=[]
    rows=[]
    with zipfile.ZipFile(root/"label.zip") as label, zipfile.ZipFile(root/"calib.zip") as cal:
        for seq,ticks in sorted(SEQ):
            labels=defaultdict(dict)
            for line in label.read(f"training/label_02/{seq:04}.txt").decode().splitlines():
                p=line.split()
                t,vid=map(int,p[:2])
                if t in ticks and p[2] in ("Car","Van") and float(p[3])<=.35 and int(p[4])<=1:
                    labels[t][vid]=p
            cameras={}
            for line in cal.read(f"training/calib/{seq:04}.txt").decode().splitlines():
                k,_,v=line.partition(":")
                if k in ("P2","P3"):
                    cameras[int(k[-1])]=np.fromstring(v,sep=" ").reshape(3,4)
            for t in ticks:
                for c in (2,3):
                    file=root/f"image_{c}"/f"{seq:04}-{t:06}.png"
                    if not file.exists():
                        raise FileNotFoundError(file)
                    image=cv.imdecode(np.frombuffer(file.read_bytes(),np.uint8),cv.IMREAD_COLOR)
                    for vid,p in labels[t].items():
                        box=projected(p,cameras[c])
                        if box is None:
                            continue
                        clipped=crop(image,box)
                        if clipped.shape[0]<20 or clipped.shape[1]<16:
                            continue
                        for condition in ("native","degraded") if c==3 else ("native",):
                            images.append(clipped if condition=="native" else weather(clipped))
                            rows.append((seq,t,c,vid,condition))
    return images,rows


def run(a):
    images,rows=dataset(a.data)
    engine=Features(a.weights)
    emb=defaultdict(list)
    for i in range(0,len(images),32):
        h,o,r,_=engine.infer(images[i:i+32])
        for k,v in (("handmade",h),("osnet",o),("resnet",r)):
            emb[k].extend(v)
    by_frame=defaultdict(lambda:defaultdict(dict))
    history=defaultdict(list)
    for i,(seq,t,c,vid,state) in enumerate(rows):
        by_frame[seq,t][c,state][vid]=i
        history[seq,c,vid,state].append((t,i))
    comparisons={}
    for condition in ("native","degraded"):
        for temporal in ("stereo_same_frame","stereo_later_probe"):
            vals=defaultdict(list)
            ranks=defaultdict(list)
            raw,true,pred=[],[],[]
            associations=defaultdict(int)
            for (seq,t),deck in sorted(by_frame.items()):
                left=deck[2,"native"]
                if temporal=="stereo_later_probe":
                    left={vid:ids[-1][1] for (s,c,vid,cond),logs in history.items() if s==seq and c==2 and cond=="native"
                          and (ids:=[(tt,i) for tt,i in logs if 12<=t-tt<=36])}
                right=deck[3,condition]
                if not left or not right:
                    continue
                opts={}
                for v,j in right.items():
                    alternatives=defaultdict(list)
                    for u,i in left.items():
                        score={k:float(vec[i]@vec[j]) for k,vec in emb.items()}
                        past=[z for ts,z in history[seq,2,u,"native"] if 0<=rows[i][1]-ts<=24]
                        score["osnet_multi"]=float(norm(np.asarray([emb["osnet"][z] for z in past]).mean(axis=0))@emb["osnet"][j])
                        score["joint"]=.8*score["osnet"]+.14*score["resnet"]+.06*score["handmade"]
                        for k,s in score.items():
                            vals[k].append((u==v,s))
                            alternatives[k].append((s,u==v))
                        opts[((0,u),(1,v))]={"joint":score["joint"],"appearance":score["osnet"]}
                    if v in left:
                        for k,options in alternatives.items():
                            ranks[k].append(max(options)[1])
                picked=choices(opts,Q["joint_gate"],.02)
                positives=len(set(left)&set(right))
                associations["true_matches"]+=sum(x[1]==y[1] for x,y in picked)
                associations["false_matches"]+=sum(x[1]!=y[1] for x,y in picked)
                associations["missed_matches"]+=positives-sum(x[1]==y[1] for x,y in picked)
                if temporal=="stereo_same_frame":
                    raw.append(len(left)+len(right))
                    true.append(len(set(left)|set(right)))
                    pred.append(len(left)+len(right)-len(picked))
            compar={}
            for k,recs in vals.items():
                y,scores=zip(*recs)
                compar[k]={"pair_ap":float(average_precision_score(y,scores)),"pair_comparisons":len(y),
                  "true_pairs":sum(y),"rank1":float(np.mean(ranks[k])) if ranks[k] else None}
            tp,fp,fn=(associations[k] for k in ("true_matches","false_matches","missed_matches"))
            comparisons[f"{condition}/{temporal}"]={"features":compar,"assignment":dict(associations),
              "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None,
              "count_sum":errors(true,raw) if true else None,"count_adjusted":errors(true,pred) if pred else None}
    save(a.out,{"source":"KITTI Tracking stereo subset, sequences 0000/0001/0005, fixed frame sample",
      "stereo_frames":len(by_frame),"descriptor_crops":len(rows),"conditions":comparisons,
      "scope":"Ground-truth 3D annotation used only to crop external validation images and score identity. Small stereo baseline with registered capture, not independent parking cameras or detector recall.",
      "degradation":"Right crop downsample 3x, resample, projective warp, blur, localized synthetic reflection, JPEG35."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("data","weights","out"):
        p.add_argument(x,type=Path)
    run(p.parse_args())
