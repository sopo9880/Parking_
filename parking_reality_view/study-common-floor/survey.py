
"""One-pass inter-camera floor correspondence feasibility from existing 2 FPS video."""
import argparse
from collections import Counter
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"study-causal-link-stage2"))
from geometry import Coordinates

CAMS=("top_left","bottom_left","bottom_right")
SIZE=(864,486)
CAMDIAG=np.hypot(*SIZE)
SPEC=json.loads(HERE.joinpath("protocol.json").read_bytes())


def seal(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def png(path,im):
    ok,buf=cv.imencode(".png",im)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    path.write_bytes(buf.tobytes())


def background(cap,cam,times,dets):
    stack=[]
    excluded=[]
    for sec in times:
        cap.set(cv.CAP_PROP_POS_FRAMES,sec*2)
        ok,frame=cap.read()
        if not ok:
            raise ValueError(f"Missing cached panel frame {sec}")
        Coordinates.check_image(frame,SIZE)
        bright=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        valid=(bright>7)&(bright<249)
        for box in dets[sec*10][cam]:
            a,b,c,d=box[:4]
            margin=max(5,.07*(c-a))
            region=Coordinates(SIZE,SIZE).bounds([a-margin,b-margin,c+margin,d+margin])
            if region:
                l,t,r,k=region
                valid[t:k,l:r]=False
        excluded.append(np.mean(~valid))
        stack.append(np.where(valid,bright,np.nan).astype(np.float32))
    data=np.asarray(stack)
    count=np.isfinite(data).sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",r"All-NaN slice encountered",RuntimeWarning)
        median=np.nanmedian(data,axis=0)
        err=np.abs(data-median)
        mad=np.nanmedian(err,axis=0)
    # Background pixels without stable visible evidence stay masked.
    stable=(count>=SPEC["min_clean_samples"])&(mad<=9)
    static=np.nan_to_num(median).astype(np.uint8)
    stable[:12]=False
    stable[-12:]=False
    stable[:,:12]=False
    stable[:,-12:]=False
    return static,stable,{"samples":len(times),"usable_background_fraction":float(stable.mean()),
                          "masked_fraction_mean":float(np.mean(excluded)),
                          "never_clean_fraction":float(np.mean(count==0))}


def feature_set(im,mask):
    valid=cv.erode(mask.astype(np.uint8),np.ones((13,13),np.uint8))
    distance=cv.distanceTransform(mask.astype(np.uint8),cv.DIST_L2,5)
    points,desc=cv.SIFT_create(nfeatures=1600,contrastThreshold=.018).detectAndCompute(im,valid)
    if not points:
        return np.empty((0,2),np.float32),None
    keep=[i for i,k in enumerate(points) if distance[int(k.pt[1]),int(k.pt[0])]>.55*k.size+3]
    return np.array([points[i].pt for i in keep],dtype=np.float32).reshape((-1,2)), desc[keep]


def line_structure(im,mask):
    # Use image-space line endpoints and crossings. A crossing alone has no
    # semantic class; it may be bay paint, a bend, a floor marking or a base.
    eligible=cv.erode(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
    edges=cv.Canny(im,50,125)
    edges[~eligible]=0
    lines=cv.HoughLinesP(edges,1,np.pi/180,21,minLineLength=23,maxLineGap=7)
    lines=[] if lines is None else lines.reshape(-1,2,2).astype(float)
    lines=sorted(lines,key=lambda l:-np.linalg.norm(l[1]-l[0]))[:125]
    intersections=[]
    for l,m in combinations(lines,2):
        a,b=l[1]-l[0],m[1]-m[0]
        cross=a[0]*b[1]-a[1]*b[0]
        if abs(cross)<.42*np.linalg.norm(a)*np.linalg.norm(b):
            continue
        u,v=np.linalg.solve(np.stack([a,-b],axis=1),m[0]-l[0])
        pt=l[0]+u*a
        if not (-.12<=u<=1.12 and -.12<=v<=1.12):
            continue
        x,y=np.rint(pt).astype(int)
        if not (0<=x<SIZE[0] and 0<=y<SIZE[1] and eligible[y,x]):
            continue
        if any(np.linalg.norm(item[0]-pt)<8 for item in intersections):
            continue
        intersections.append((pt,a/np.linalg.norm(a),b/np.linalg.norm(b)))
    return lines,intersections


def matches(a,b):
    if a is None or b is None or min(len(a),len(b))<2:
        return []
    engine=cv.BFMatcher(cv.NORM_L2)

    def unique(left,right):
        return {x.queryIdx:x.trainIdx for candidates in engine.knnMatch(left,right,k=2)
                if len(candidates)==2 for x,y in [candidates] if x.distance<SPEC["sift_ratio"]*y.distance}

    fwd,rev=unique(a,b),unique(b,a)
    return sorted((i,j) for i,j in fwd.items() if rev.get(j)==i)


def fit_cell(points):
    return (np.floor(points[:,0]/96).astype(int)+np.floor(points[:,1]/72).astype(int))%2==0


def thin(a,b):
    indexes=[]
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if all(np.linalg.norm(x-a[j])>=12 and np.linalg.norm(y-b[j])>=12 for j in indexes):
            indexes.append(i)
    return a[indexes],b[indexes]


def nondegenerate(points):
    if len(points)<4:
        return False
    sv=np.linalg.svd(points-points.mean(axis=0),compute_uv=False)
    return bool(sv[-1]>0 and sv[-1]/sv[0]>=.12 and cv.contourArea(cv.convexHull(points.astype(np.float32)))>=SPEC["min_hull_px2"])


def project(matrix,p):
    q=cv.perspectiveTransform(np.asarray(p,np.float64).reshape(-1,1,2),matrix).reshape(-1,2)
    return q


def error(matrix,a,b):
    return np.maximum(np.linalg.norm(project(matrix,a)-b,axis=1),
                     np.linalg.norm(project(np.linalg.inv(matrix),b)-a,axis=1))


def structure_hits(matrix,a,b,j0,j1):
    count=0
    for x,y in zip(a,b,strict=True):
        first=[k for k in j0 if np.linalg.norm(k[0]-x)<=18]
        second=[k for k in j1 if np.linalg.norm(k[0]-y)<=18]
        for point,v,w in first:
            trans=project(matrix,np.array([point,point+v*12,point+w*12]))
            if any(np.linalg.norm(trans[0]-dest)<=6 and angles_match(trans[1:]-trans[0],p,q)
                   for dest,p,q in second):
                count+=1
                break
    return count


def angles_match(a,b,c):
    norms=np.linalg.norm(a,axis=1)
    if min(norms)<1e-6:
        return False
    cos=np.abs((a/norms[:,None])@np.stack([b,c],axis=1))
    limit=np.cos(np.deg2rad(23))
    return max(min(cos[0,0],cos[1,1]),min(cos[0,1],cos[1,0]))>=limit


def validate_matrix(fa,fb,ha,hb,structures):
    info={"fit_matches":len(fa),"heldout_matches":len(ha),"verified":False}
    # Require both fit and independent validation correspondences before even
    # constructing a homography. Do not replace the split or rerun with looser rules.
    if len(fa)<SPEC["fit_min"] or len(ha)<SPEC["holdout_min"]:
        return None,dict(info,reason="INSUFFICIENT_SPLIT_CORRESPONDENCES")
    if not all(nondegenerate(points) for points in (fa,fb,ha,hb)):
        return None,dict(info,reason="INSUFFICIENT_SPATIAL_SPREAD")
    cv.setRNGSeed(894)
    matrix,flags=cv.findHomography(fa,fb,cv.RANSAC,SPEC["fit_error_px"],maxIters=3500,confidence=.999)
    if matrix is None or flags is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-10:
        return None,dict(info,reason="NO_STABLE_FIT")
    train=error(matrix,fa,fb)
    test=error(matrix,ha,hb)
    good_train=train<=SPEC["fit_error_px"]
    good_test=test<=SPEC["holdout_error_px"]
    def coverage(p):
        return len({(int(x//96),int(y//72)) for x,y in p})
    support=(int(good_train.sum()),int(good_test.sum()))
    info.update(fit_inliers=support[0],heldout_inliers=support[1],
                heldout_median_px=float(np.median(test)),heldout_p95_px=float(np.percentile(test,95)))
    if (support[0]<max(SPEC["fit_min"],SPEC["fit_min_fraction"]*len(fa))
        or support[1]<max(SPEC["holdout_min"],SPEC["holdout_min_fraction"]*len(ha))
        or not all(nondegenerate(points) for points in (fa[good_train],fb[good_train],ha[good_test],hb[good_test]))
        or coverage(ha[good_test])<3 or coverage(hb[good_test])<3):
        return None,dict(info,reason="INDEPENDENT_GEOMETRY_REJECTED")
    for hom,x,y in ((matrix,fa[good_train],ha[good_test]),(np.linalg.inv(matrix),fb[good_train],hb[good_test])):
        vertices=cv.convexHull(np.vstack([x,y]).astype(np.float32)).reshape(-1,2)
        denominators=vertices@hom[2,:2]+hom[2,2]
        if min(np.abs(denominators))<1e-8 or np.ptp(np.sign(denominators)):
            return None,dict(info,reason="PROJECTIVE_POLE_INSIDE_SUPPORT")
    first,second=structures
    fit_count=structure_hits(matrix,fa[good_train],fb[good_train],*first)
    held_count=structure_hits(matrix,ha[good_test],hb[good_test],*second)
    info.update(fit_structure_matches=fit_count,heldout_structure_matches=held_count)
    if fit_count<SPEC["min_distinct_marking_anchors"]["fit"] or held_count<SPEC["min_distinct_marking_anchors"]["holdout"]:
        return None,dict(info,reason="NO_DISTINCT_STRUCTURAL_SUPPORT")
    # Independent spatial support must significantly beat permuted validation
    # associations; a second almost equally supported fit is ambiguous.
    rng=np.random.default_rng(19)
    null=[int((error(matrix,ha,hb[rng.permutation(len(hb))])<=SPEC["holdout_error_px"]).sum()) for _ in range(199)]
    p=(1+sum(value>=support[1] for value in null))/200
    info["permutation_p"]=p
    remain=~good_train
    if remain.sum()>=max(4,.75*support[0]):
        alt,flags=cv.findHomography(fa[remain],fb[remain],cv.RANSAC,SPEC["fit_error_px"],maxIters=1500)
        if alt is not None and flags is not None and flags.sum()>=.75*support[0]:
            return None,dict(info,reason="COMPETING_HOMOGRAPHY")
    if p>.025:
        return None,dict(info,reason="HELDOUT_CORRESPONDENCES_NOT_DISTINCT")
    return matrix,dict(info,reason="VERIFIED_IMAGE_PLANE",verified=True)


def points_for_pair(left,right,phase,want_fit):
    u,v=left[phase],right[phase]
    p=np.asarray(matches(u["desc"],v["desc"]),dtype=int).reshape((-1,2))
    a,b=u["points"][p[:,0]],v["points"][p[:,1]]
    keep=fit_cell(a)==want_fit
    x,y=thin(a[keep],b[keep])
    return x,y,len(p)


def supported_region(matrix,data,fa,fb,ha,hb):
    train=error(matrix,fa,fb)<=SPEC["fit_error_px"]
    test=error(matrix,ha,hb)<=SPEC["holdout_error_px"]
    spans=[]
    for item,points in zip(data,(np.vstack([fa[train],ha[test]]),np.vstack([fb[train],hb[test]])),strict=True):
        shape=np.zeros(SIZE[::-1],np.uint8)
        cv.fillConvexPoly(shape,np.rint(cv.convexHull(points)).astype(int),1)
        local=shape.astype(bool)&item["fit"]["mask"]&item["holdout"]["mask"]
        spans.append(local)
    a,b=spans
    common=a&cv.warpPerspective(b.astype(np.uint8),np.linalg.inv(matrix),SIZE,flags=cv.INTER_NEAREST).astype(bool)
    return common


def trajectory_projection(matrix,region,cam_a,cam_b,paths):
    # The paths already contain only moving detections; project bottom centers
    # inside verified overlap. Points outside it remain unknown.
    def selected(camera,hom,mask):
        kept={}
        for key,path in paths.items():
            if not key.startswith(camera+":"):
                continue
            contacts=np.array([[(box[0]+box[2])/2,box[3]] for _,box in path])
            q=project(hom,contacts)
            pts=[]
            for (t,box),pt in zip(path,q,strict=True):
                if not np.isfinite(pt).all():
                    continue
                x,y=np.rint(pt).astype(int)
                if 0<=x<SIZE[0] and 0<=y<SIZE[1] and mask[y,x]:
                    pts.append([t,*pt.tolist(),int(box[5])])
            if pts:
                kept[key]=pts
        return kept
    a=selected(cam_a,np.eye(3),region)
    b=selected(cam_b,np.linalg.inv(matrix),region)
    candidates=[]
    for left,x in a.items():
        by_time={i[0]:i for i in x}
        for right,y in b.items():
            close=[(np.linalg.norm(np.subtract(j[1:3],by_time[j[0]][1:3])),j[0]) for j in y if j[0] in by_time]
            if len(close)>=4 and np.median([d for d,t in close])<=12:
                candidates.append({"a":left,"b":right,"simultaneous_samples":len(close),
                                   "median_px":float(np.median([d for d,t in close]))})
    return {"camera_a_tracks":a,"camera_b_tracks":b,"spatial_candidates":candidates}


def survey(archive,panels,paths,out,metrics,work):
    started=perf_counter()
    cv.setNumThreads(2)
    rows=dict(json.loads(line) for line in (archive/"detections.jsonl").read_text(encoding="utf-8").splitlines())
    out.mkdir(parents=True,exist_ok=True)
    data={}
    for slot,cam in enumerate(CAMS):
        # The prior is a search mask only. Preserve its sparse observed support;
        # a small neighborhood includes paint or curb beside a track.
        zones=np.load(archive/f"zones-{cam}.npy")
        road=Coordinates(zones.shape[::-1],SIZE).mask(np.isin(zones,[1,3]))
        road=cv.dilate(road.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(73,73))).astype(bool)
        data[cam]={}
        cap=cv.VideoCapture(str(panels/f"{cam}.mp4"))
        try:
            for phase,(start,end,step) in SPEC["sampling_seconds"].items():
                image,stable,measured=background(cap,slot,range(start,end+1,step),rows)
                mask=stable&road
                points,desc=feature_set(image,mask)
                lines,junctions=line_structure(image,mask)
                measured.update(features=len(points),lines=len(lines),junctions=len(junctions),
                                floor_search_fraction=float(mask.mean()),unknown_background_fraction=float((~stable).mean()))
                data[cam][phase]={"mask":mask,"points":points,"desc":desc,"junctions":junctions,"stats":measured}
                png(out/f"{cam}-{phase}-observed-background.png",np.where(stable,image,0))
                png(out/f"{cam}-{phase}-search-mask.png",mask.astype(np.uint8)*255)
        finally:
            cap.release()
    summary={}
    pending={}
    for a,b in combinations(CAMS,2):
        x,y=data[a],data[b]
        fa,fb,n_fit=points_for_pair(x,y,"fit",True)
        ha,hb,n_held=points_for_pair(x,y,"holdout",False)
        keep=[i for i,(u,v) in enumerate(zip(ha,hb,strict=True)) if all(np.linalg.norm(u-f)>=22 and
              np.linalg.norm(v-g)>=22 for f,g in zip(fa,fb,strict=True))]
        removed=len(ha)-len(keep)
        ha,hb=ha[keep],hb[keep]
        structure=tuple((x[phase]["junctions"],y[phase]["junctions"]) for phase in ("fit","holdout"))
        matrix,info=validate_matrix(fa,fb,ha,hb,structure)
        info.update(fit_reciprocal_all=n_fit,holdout_reciprocal_all=n_held,heldout_near_fit_removed=removed)
        key=f"{a}__{b}"
        if matrix is not None:
            region=supported_region(matrix,(x,y),fa,fb,ha,hb)
            if region.any():
                projected=trajectory_projection(matrix,region,a,b,json.loads(paths.read_bytes())["paths"])
                pending[key]={"matrix":matrix.tolist(),"projected":projected}
                info["verified_fraction_a"]=float(region.mean())
                info["spatial_path_candidates"]=len(projected["spatial_candidates"])
                png(out/f"{key}-verified-overlap.png",region.astype(np.uint8)*255)
            else:
                info.update(verified=False,reason="NO_OBSERVED_COMMON_REGION")
        summary[key]=info
    # Work windows are opened for a post-fit regression only.
    cases=[row for row in json.loads(work.read_bytes())["records"] if row["continuity"]=="extension"]
    if len(cases)!=5:
        raise ValueError("Expected 5 sealed continuity regression cases")
    cameras={"M02":("top_left","bottom_left"),"M03":("top_left","bottom_left"),
             "M04":("bottom_left","top_left"),"M10":("bottom_right","bottom_left"),
             "M15":("bottom_right","bottom_left")}
    testable=0
    for row in cases:
        ca,cb=sorted(cameras[row["id"]],key=CAMS.index)
        entry=pending.get(f"{ca}__{cb}")
        if not entry:
            continue
        matches=entry["projected"]["spatial_candidates"]
        left=entry["projected"]["camera_a_tracks"]
        if any(any(row["first_s"]<=pt[0]<=row["end_s"] for pt in left[match["a"]]) for match in matches):
            testable+=1
    if pending:
        (out/"verified-projections-local.json").write_text(json.dumps(pending),encoding="utf-8")
    output={"pairs":summary,"cameras":{cam:{key:info["stats"] for key,info in phases.items()}
                                    for cam,phases in data.items()},
            "verified_pairs":sum(x["verified"] for x in summary.values()),
            "work_windows":len(cases),"work_windows_with_spatial_path_candidate":testable,
            "detection_cache_sha256":seal(archive/"detections.jsonl"),
            "work_reference_sha256":seal(work),"elapsed_s":perf_counter()-started}
    metrics.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","panels","paths","out","metrics","work"):
        cli.add_argument(name,type=Path)
    survey(**vars(cli.parse_args()))
