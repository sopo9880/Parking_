"""Check if other local project recordings re-observe the same fixed CCTV panels.
No image leaves this process. No site filenames, dates, coordinates or matches are exported.
"""
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

from base import OUT, CAMS, dump, source, sha
sys.path.append(str(Path(__file__).resolve().parents[1]))
from reconstruct import sample_video, detect_grid, panel_quads


def descriptor(im):
    s=cv.SIFT_create()
    k,d=s.detectAndCompute(im,None)
    return np.asarray([p.pt for p in k]),d


def corners(w,h):
    return np.float32([[0,0],[w,0],[w,h],[0,h]])


def good(xs,ys):
    return {(a.queryIdx,a.trainIdx) for a,b in cv.BFMatcher().knnMatch(xs,ys,k=2)
            if a.distance<.8*b.distance}


def match(ref,target,shape):
    px,fd=ref
    py,gd=target
    result=dict(passed=False,inliers=0,coverage=0.)
    if min(len(px),len(py))<4:return result
    pairs=sorted(good(fd,gd)&{(j,i) for i,j in good(gd,fd)})
    if len(pairs)<4:return result
    p,q=np.array(pairs).T
    m,_=cv.findHomography(px[p],py[q],cv.USAC_MAGSAC,3.)
    if m is None or not np.isfinite(m).all():return result
    pred=cv.perspectiveTransform(px[p,None],m)[:,0]
    ok=np.linalg.norm(pred-py[q],axis=1)<=3
    support=px[p[ok]]
    area=cv.contourArea(cv.convexHull(support.astype(np.float32)))/(432*243) if len(support)>2 else 0.
    quad=cv.perspectiveTransform(corners(432,243)[None],m)[0]
    fraction=cv.contourArea(quad)/np.prod(shape)
    result.update(inliers=len(support),coverage=area)
    if len(support)>=12 and area>=.1 and cv.isContourConvex(quad) and .03<=fraction<=1.05:
        result.update(passed=True,polygon=quad)
    return result


def trio(results):
    if not all(m['passed'] for m in results):return False
    for i in range(len(results)):
        for j in range(i):
            a,b=results[i]['polygon'],results[j]['polygon']
            overlap=cv.intersectConvexConvex(a,b)[0]
            if overlap>.05*min(cv.contourArea(a),cv.contourArea(b)):return False
    return True


def signature(img):
    gray=cv.resize(img,(216,122),interpolation=cv.INTER_AREA).astype(np.float32)
    p=gray-cv.GaussianBlur(gray,(0,0),3.)
    v=np.clip(p,-25,25)
    return v/np.maximum(np.linalg.norm(v),.0001)


def panel_check(gray,grid,ref):
    other=[]
    for quad in panel_quads(grid):
        M=cv.getPerspectiveTransform(np.float32(quad),corners(432,243))
        other.append(signature(cv.warpPerspective(gray,M,(432,243))))
    return np.einsum('ijk,ljk->il',np.asarray(ref),np.asarray(other))


def names():
    p=source()
    others=sorted(f for f in p.parent.iterdir() if f.suffix.lower()=='.mp4')
    baseline=p.parent.parent/'CCTV'/'connetHD.mp4'
    if baseline.exists():others.append(baseline)
    return [p]+others


def check():
    start=perf_counter()
    buf=np.load(OUT/'prefix-local.npy', mmap_mode='r')
    ref=np.median(buf[:,::20],axis=1).astype(np.uint8)
    features=[descriptor(a) for a in ref]
    signals=[signature(a) for a in ref]
    summary=[]; has_date=[];audit=[]
    for j,path in enumerate(names()):
        frames,meta=sample_video(path,12,650 if not j else 0,None)
        if len(frames)!=12:
            raise ValueError('Missing video samples')
        if j and sorted([meta['source_width'],meta['source_height']])!=[720,1280]:
            raise ValueError('Review additional file provenance')
        # Rotated phone clips report their long side vertically through OpenCV.
        if meta['source_height']>meta['source_width']:
            frames=[cv.resize(frame,(540,960),interpolation=cv.INTER_AREA) for frame in frames]
        stamp=json.loads(subprocess.check_output(['ffprobe','-loglevel','error','-show_entries',
                   'format_tags=creation_time','-of','json',str(path)]))['format'].get('tags',{}).get('creation_time')
        if stamp:has_date.append(stamp[:10])
        history=[];intact=0;correlations=[]
        for frame in frames:
            gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            found=detect_grid(frame)
            if found:correlations.append(panel_check(gray,found[0],signals))
            scene=descriptor(gray)
            trial=[match(vec,scene,gray.shape) for vec in features]
            intact+=int(trio(trial))
            history.append(trial)
        result=dict(source='reference_holdout' if j==0 else 'other_'+str(j),samples=len(frames),
                    recorded_date_available=bool(stamp),grid=len(correlations),all_matched=intact,
                    cameras={})
        for k,c in enumerate(CAMS):
            times=[u[k] for u in history]
            part=dict(passes=sum(u['passed'] for u in times),
                 inliers_median=float(np.median([u['inliers'] for u in times])),
                 max_inliers=max(u['inliers'] for u in times),
                 support_median=np.median([u['coverage'] for u in times]))
            if correlations:
                m=np.median(np.stack(correlations)[:,k],axis=0)
                ranked=np.sort(m)
                part.update(best_panel=int(m.argmax()),best=float(ranked[-1]),margin=float(ranked[-1]-ranked[-2]))
            result['cameras'][c]=part
        result['candidate_same_views']=bool(intact>=6)
        summary.append(result)
        audit.append(dict(input_hash=sha(path),samples=meta,details=history,correlations=correlations))
        print(j,len(correlations),intact,[(v['passes'],v['max_inliers'],round(v.get('best',-1),3)) for v in
               result['cameras'].values()],flush=True)
    dump('archive-local.json',audit)
    dump('archive.json',dict(tests=summary,recorded_dates=len(set(has_date)),dated_files=len(has_date),
            is_verified_capture_time=False,elapsed_s=perf_counter()-start))


if __name__=='__main__':
    check()
