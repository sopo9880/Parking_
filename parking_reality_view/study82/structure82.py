"""Analyze image-domain evidence without estimating any physical camera geometry."""
import argparse
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np

from frames82 import VIEWS,frame_file,image_read,image_write,RULE,save
from score82 import hist_data

SIZE=(480,270)


def small(image):
    return cv.resize(image,SIZE,interpolation=cv.INTER_AREA)


def gray(image):
    return cv.cvtColor(image,cv.COLOR_BGR2GRAY)


def mask_boxes(boxes):
    result=np.ones(SIZE[::-1],np.uint8)*255
    for hit in boxes:
        a,b,c,d=np.rint(hit["box"]).astype(int)
        cv.rectangle(result,(max(a-4,0),max(b-4,0)),(min(c+4,479),min(d+4,269)),0,-1)
    return result


def background(frames,allowed):
    stack=np.stack([gray(im).astype(np.float32) for im in frames])
    good=np.stack([m.astype(bool) for m in allowed])
    stack[~good]=np.nan
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            middle=np.nanmedian(stack,axis=0)
            deviation=np.nanmedian(np.abs(stack-middle[None]),axis=0)
    count=good.sum(axis=0)
    seen=(count>=3) & (deviation < 13)
    result=np.where(seen,middle,0).astype(np.uint8)
    view=cv.cvtColor(result,cv.COLOR_GRAY2BGR)
    view[~seen]=[69,45,43]
    return view,seen,count


def local_geometry(image,mask):
    lines=cv.createLineSegmentDetector().detect(gray(image))[0]
    long=[]
    if lines is not None:
        for segment in lines.reshape(-1,4):
            a,b,c,d=segment
            p=np.rint([(a+c)*.5,(b+d)*.5]).astype(int)
            if np.linalg.norm([a-c,b-d])>=22 and mask[p[1],p[0]]:
                long.append(segment)
    theta=(np.degrees(np.arctan2([z[3]-z[1] for z in long],[z[2]-z[0] for z in long]))+180)%180
    hist=np.histogram(theta,18,(0,180))[0]
    return long,hist.tolist()


def match(orb,first,second):
    p1,d1=first
    p2,d2=second
    empty={"ratio_matches":0,"symmetric":0,"homography_ransac_inliers":0,"occupied_quadrants":0,"verified_candidate":False}
    if d1 is None or d2 is None or len(d1)<2 or len(d2)<2:
        return empty
    bf=cv.BFMatcher(cv.NORM_HAMMING)
    def direction(x,y):
        return {pair[0].queryIdx:pair[0].trainIdx for pair in bf.knnMatch(x,y,k=2)
                if len(pair)==2 and pair[0].distance<.72*pair[1].distance}
    f=direction(d1,d2)
    r=direction(d2,d1)
    pair=[(a,b) for a,b in f.items() if r.get(b)==a]
    empty.update(ratio_matches=len(f),symmetric=len(pair))
    if len(pair)<8:
        return empty
    x=np.float32([p1[a].pt for a,_ in pair])
    y=np.float32([p2[b].pt for _,b in pair])
    H,m=cv.findHomography(x,y,cv.RANSAC,2.5)
    if H is None:
        return empty
    good=m.ravel().astype(bool)
    spread=len({(px>240,py>135) for px,py in x[good]})
    return {**empty,"homography_ransac_inliers":int(good.sum()),"occupied_quadrants":spread,
            "verified_candidate":bool(good.sum()>=25 and good.mean()>=.65 and spread>=3)}


def run(root):
    refs=hist_data([root/"sweep"])
    confirmed=refs["v26m"][1]
    folder=root/"structure"
    folder.mkdir(exist_ok=True)
    dev=[t*2 for t in RULE["sampling"]["screen_DEV_seconds"]]
    orb=cv.ORB_create(nfeatures=1200)
    layouts={}
    info={}
    weights={}
    for tile in VIEWS:
        allowed=[mask_boxes(confirmed[tile][t]) for t in dev]
        info[tile]={}
        for name in ("r77","native"):
            frames=[small(image_read(frame_file(root/"frames",t,name,tile))) for t in dev]
            view,seen,count=background(frames,allowed)
            lines,hist=local_geometry(view,seen)
            points,features=orb.detectAndCompute(gray(view),seen.astype(np.uint8)*255)
            weights[tile,name]=(points,features)
            diagram=view.copy()
            for line in lines:
                a,b,c,d=np.rint(line).astype(int)
                cv.line(diagram,(a,b),(c,d),(200,196,88),1,cv.LINE_AA)
            image_write(folder/f"{tile}-{name}-background.png",view)
            image_write(folder/f"{tile}-{name}-line-proxies.png",diagram)
            np.savez_compressed(folder/f"{tile}-{name}-evidence.npz",witness_count=count,stable_visible=seen)
            snapshots=[local_geometry(im,m.astype(bool))[1] for im,m in zip(frames,allowed,strict=True)]
            snapshots=np.asarray(snapshots)
            distributions=snapshots/np.maximum(snapshots.sum(axis=1,keepdims=True),1)
            info[tile][name]={"stable_mask_fraction":float(seen.mean()),"line_segments":len(lines),
                "dominant_orientation_bin_10deg":int(np.argmax(hist)),"line_histogram":hist,
                "line_angle_distribution_L1_mean_to_median":float(np.abs(distributions-np.median(distributions,axis=0)).sum(axis=1).mean()),
                "orb_features_on_accumulated_still":len(points)}
        info[tile]["same_camera_native_vs_r77"]=match(orb,weights[tile,"r77"],weights[tile,"native"])
    across={}
    for t,u in combinations(VIEWS,2):
        across[f"{t}__{u}"]={k:match(orb,weights[t,k],weights[u,k]) for k in ("r77","native")}
    save(folder/"metrics.json",{"views":info,"across":across,"witness_rule":"20 DEV frames; subtract model boxes; >=3 observations and median residual <13",
        "meaning":"Image line/feature repeatability proxies; physical lines, camera parameters and vehicle contact are unverified.",
        "physical_retest":False})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
