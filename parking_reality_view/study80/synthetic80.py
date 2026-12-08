"""Generate a controlled parking scene and assess camera fits against known ground points."""
from pathlib import Path
import argparse
from time import perf_counter

import cv2 as cv
import numpy as np

from collect80 import dump
from geometry79 import basis, ground
from joint_vehicle import pack, solve, unpack
from reconstruct import caption, image_write

H=270
W=480
K=np.array([[360.,0.,257.],[0.,360.,122.],[0.,0.,1.]])
HEIGHT=3.2
R_VEC=np.array([.33,.03,-.035])
LENS=np.array([-.063,0.,0.,0.,0.])
R=cv.Rodrigues(R_VEC)[0]
UP=R@np.array([0.,-1.,0.])
MONITOR=np.float32([[18,13],[507,0],[520,290],[3,278]])
PANEL=np.float32([[0,0],[479,0],[479,269],[0,269]])
DIST=cv.getPerspectiveTransform(PANEL,MONITOR)
CAL=cv.getPerspectiveTransform(MONITOR+np.float32([[1,-1],[-2,1],[2,-1],[0,2]]),PANEL)
POST=CAL@DIST
CROP=np.array([[1.14,0,-24],[0,1.08,-8],[0,0,1.]])
RNG=np.random.default_rng(80)
SPECS=[(3.7,1.55,1.38),(4.6,1.75,1.51),(5.15,2.09,1.84),(4.25,1.7,1.52),
       (4.65,1.78,1.6),(4.9,1.93,1.82),(3.8,1.66,1.42),(4.35,1.9,1.71)]


def project(xyz):
    pts=np.asarray(xyz,float)
    return cv.projectPoints(pts,R_VEC,np.zeros(3),K,LENS)[0][:,0]


def digital(uv):
    return cv.perspectiveTransform(np.asarray(uv,np.float32)[None],POST@CROP)[0]


def car(center,dims,yaw):
    length,width,tall=dims
    offsets=np.asarray([(x,y,z) for y in (0,-tall)
                        for x,z in ((-width/2,-length/2),(width/2,-length/2),
                                    (width/2,length/2),(-width/2,length/2))])
    yaw_matrix=cv.Rodrigues(np.array([0.,yaw,0.]))[0]
    return offsets@yaw_matrix.T+center


def draw_car(frame,image_points,color):
    for face in ([0,1,2,3],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]):
        polygon=np.rint(image_points[face]).astype(np.int32)
        cv.fillConvexPoly(frame,polygon,color)
        cv.polylines(frame,[polygon],True,(51,52,54),1,cv.LINE_AA)


def samples():
    rows=[]; sets=[]
    pillar=np.rint(project([[1.5,0,10],[2.1,0,10],[2.1,HEIGHT,10],[1.5,HEIGHT,10]])).astype(np.int32)
    for t in range(20):
        frame=np.full((H,W,3),(70,77,85),np.uint8)
        for a in np.linspace(-5.6,5.6,8):
            edge=np.rint(project([[a,HEIGHT,7],[a,HEIGHT,19]])).astype(int)
            cv.line(frame,*edge,(191,196,176),2,cv.LINE_AA)
        records=[]
        for i,dim in enumerate(SPECS):
            angle=(0.0 if i%2==0 else np.pi/2)
            pos=np.array([-4.6+1.35*i,HEIGHT,8.0+i*.95])
            v=np.array([np.sin(angle),0.,np.cos(angle)])
            speed=0. if i==7 else (.075+.008*i)
            pos+=t*speed*v
            q=project(car(pos,dim,angle))
            draw_car(frame,q,(70+11*i,171-8*i,128+9*i))
            if speed:
                center=project([pos])[0]
                contact=q[:4][np.argmax(q[:4,1])]
                heading=project([pos+.4*v])[0]-center
                record={"id":i,"frame":t,"class":2,"contact":contact.tolist(),
                        "heading_image":(heading/np.linalg.norm(heading)).tolist(),
                        "box":np.r_[q.min(axis=0),q.max(axis=0)].tolist(),
                        "truth_center":pos.tolist(),"truth_shape":dim,"ground_center_uv":center.tolist(),
                        "corners_clean":q.tolist()}
                if np.all(np.isfinite(q)) and q[:,0].min()>0 and q[:,0].max()<W and q[:,1].min()>0 and q[:,1].max()<H:
                    records.append(record)
        occluded=frame.copy()
        cv.fillConvexPoly(occluded,pillar,(109,114,118))
        glare=np.zeros_like(frame)
        cv.ellipse(glare,(323,164),(51,16),-58,0,360,(70,76,91),-1)
        glare=cv.GaussianBlur(glare,(19,19),5)
        combined=cv.add(occluded,glare)
        crop=cv.warpPerspective(combined,CROP,(W,H))
        filmed=cv.warpPerspective(crop,DIST,(528,296))
        low=cv.resize(filmed,(264,148),interpolation=cv.INTER_AREA)
        ok,encoded=cv.imencode(".jpg",low,[cv.IMWRITE_JPEG_QUALITY,36])
        if not ok:raise OSError("Could not produce compressed synthetic screen")
        compressed=cv.imdecode(encoded,cv.IMREAD_COLOR)
        degraded=cv.warpPerspective(cv.resize(compressed,(528,296)),CAL,(W,H))
        for rec in records:
            full=np.asarray(rec["corners_clean"])
            mask=np.zeros((H,W),np.uint8)
            cv.fillConvexPoly(mask,cv.convexHull(np.rint(full).astype(np.int32)),255)
            was=int(np.count_nonzero(mask))
            cv.fillConvexPoly(mask,pillar,0)
            if np.count_nonzero(mask)<.72*was:continue
            cut=cv.warpPerspective(mask,POST@CROP,(W,H),flags=cv.INTER_NEAREST)
            y,x=np.nonzero(cut)
            if len(x)<55:continue
            noisy=RNG.normal(0,.9,(2,2))
            center=np.asarray(rec["ground_center_uv"])
            g0=digital(np.array([center]))[0]
            ip=digital(np.array([center,center+np.asarray(rec["heading_image"])*4]))
            hd=ip[1]-ip[0]
            lower=y>=np.quantile(y,.91)
            modified={**rec,"box":(np.array([x.min(),y.min(),x.max(),y.max()])+noisy.ravel()).tolist(),
                      "contact":[float(np.median(x[lower])+noisy[0,0]),float(np.max(y)+noisy[0,1])],
                      "heading_image":(hd/max(np.linalg.norm(hd),1e-9)).tolist(),
                      "ground_center_uv":g0.tolist()}
            rows.append((rec,modified))
        if t in (2,10,17):sets.append(np.hstack([caption(frame,"Synthetic clean | known calibration"),
                                                caption(degraded,"Synthetic degraded | known ground truth")]))
    return rows,sets


def evaluate(entries,out):
    report={}
    starting=pack(np.array([[390.,0.,240.],[0.,390.,135.],[0.,0.,1.]]),[0.,-.97,-.243],height=3.1)
    q0=pack(K,UP,height=HEIGHT,k1=LENS[0])
    for i,label in enumerate(("clean","degraded")):
        allrows=[a[i] for a in entries]
        train=[r for r in allrows if r["frame"]<10 and r["id"]<5]
        held=[r for r in allrows if r["frame"]>=10 and r["id"]>=5]
        result=solve(train,starting,"robust_vehicle")
        report[label]={"dev":len(train),"heldout_new_vehicle_observations":len(held),"fit":result}
        target=np.asarray([r["truth_center"] for r in held])@R.T@basis(UP)/HEIGHT
        pix=np.asarray([r["ground_center_uv"] for r in held])
        candidates={"known_optics_direct_pixel":q0,"unfitted_initial":starting}
        if result:candidates["train_vehicle_joint"]=np.asarray(result["parameters"])
        for m,x in candidates.items():
            intr,up,height,dist=unpack(x)
            pred=ground(pix,intr,up,dist)
            expected=basis(UP)
            plane=basis(up)
            # Each pose uses its own basis, expressed in the known camera basis for scoring.
            aligned=(pred@plane.T-up)@expected
            ok=np.all(np.isfinite(aligned),axis=1)
            err=np.linalg.norm(aligned[ok]-target[ok],axis=1)
            report[label][m]={"points":len(err),"val_relative_error_p50_p95":np.quantile(err,[.5,.95]).tolist() if len(err) else None}
        if label=="degraded":
            ideal=cv.perspectiveTransform(np.asarray(pix,np.float32)[None],np.linalg.inv(POST@CROP))[0]
            pred=ground(ideal,K,UP,LENS[0])
            err=np.linalg.norm(pred-target,axis=1)
            report[label]["known_monitor_correction_control"]={"points":len(err),"val_relative_error_p50_p95":np.quantile(err,[.5,.95]).tolist()}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    out=p.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    rows,images=samples()
    for i,im in enumerate(images):image_write(out/f"synthetic-scene-{i}.png",im)
    metrics=evaluate(rows,out)
    dump(out/"metrics.json",{"conditions":["fixed CCTV","noncentral principal point","perspective monitor rephotograph",
                                          "digital crop","low resolution","JPEG compression","parked car","pillar","glare","varied vehicle shapes"],
                             "parameters":{"K":K.tolist(),"height":HEIGHT,"world_to_camera":R.tolist(),"k1":float(LENS[0]),
                                           "effective_synthetic_post_transform":(POST@CROP).tolist()},
                             "validation":metrics,"seconds":perf_counter()-start})
