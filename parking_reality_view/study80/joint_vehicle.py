"""Joint camera and track-shared vehicle box fitting with development-only estimates."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from assess import load
from collect80 import PROTOCOL, VIEWS, dump, median_camera
from geometry79 import basis, ground, unit
from reconstruct import caption, image_write
from sensitivity import angles, vector

RANGES={k:np.asarray(v) for k,v in PROTOCOL["vehicle"]["range_m"].items()}
CLASSES={2:"car",5:"bus",7:"truck"}
WHEEL_CONF=PROTOCOL["vehicle"]["landmark_confidence"]
EDGES=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]


def pack(K,up,height=3.2,k1=0.):
    r,p=angles(up)
    return np.array([np.log(K[1][1]),K[0][2],K[1][2],r,p,np.log(height),k1])


def unpack(p):
    fy=np.exp(p[0])
    K=np.array([[fy,0.,p[1]],[0.,fy,p[2]],[0.,0.,1.]])
    return K,vector(p[3],p[4]),np.exp(p[5]),p[6]


def direct_project(points,K,k1):
    Z=points[...,2]
    xy=points[...,:2]/np.maximum(Z[...,None],.03)
    radial=1+k1*np.sum(xy**2,axis=-1,keepdims=True)
    return xy*radial*np.diag(K)[:2]+K[:2,2]


def make_batch(rows):
    return {"box":np.asarray([r["box"] for r in rows],dtype=float).reshape(-1,4),
            "anchor":np.asarray([r["contact"] for r in rows],dtype=float).reshape(-1,2),
            "direction":np.asarray([r["heading_image"] for r in rows],dtype=float).reshape(-1,2)}


def geometry(p,batch,dims):
    K,up,height,k=unpack(p)
    start=batch["anchor"].copy()
    # A small inset from the closest silhouette edge is a proxy for the
    # footprint center. It is held fixed and never treated as tire GT.
    start[:,1]-=.06*(batch["box"][:,3]-batch["box"][:,1])
    endpoint=start+5*batch["direction"]
    a=ground(start,K,up,k,height=height,margin=.02)
    b=ground(endpoint,K,up,k,height=height,margin=.02)
    ok=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
    a[~ok]=[0.,8.];b[~ok]=[0.,9.]
    direction=unit(b-a)
    lateral=np.column_stack((direction[:,1],-direction[:,0]))
    axes=basis(up)
    footprint = (a[:,None]+dims[:,None,0,None]*direction[:,None]*np.array([-.5,.5,.5,-.5])[None,:,None]+
                 dims[:,None,1,None]*lateral[:,None]*np.array([-.5,-.5,.5,.5])[None,:,None])
    bottom=footprint@axes.T-height*up
    top=bottom+dims[:,None,2,None]*up
    box3=np.concatenate((bottom,top),axis=1)
    pts=direct_project(box3,K,k)
    bounds=np.c_[pts.min(axis=1),pts.max(axis=1)]
    wheels=direct_project(.78*bottom+.22*(a@axes.T-height*up)[:,None]+.19*dims[:,None,2,None]*up,K,k)
    return bounds,pts,wheels,ok & (box3[...,2].min(axis=1)>.10)


def bounds_loss(pred,batch,valid):
    scale=np.maximum((batch["box"][:,3]-batch["box"][:,1])[:,None],15)
    error=(pred-batch["box"])/scale
    error[~valid]=2.
    return error.ravel()


def solve(rows, center, mode, prior_up=None):
    if len(rows)<8 or len({r["id"] for r in rows})<2:
        return None
    batch=make_batch(rows)
    tracks=sorted(set(r["id"] for r in rows))
    classes=[CLASSES[next(r["class"] for r in rows if r["id"]==i)] for i in tracks]
    ids=np.array([tracks.index(r["id"]) for r in rows])
    priors=np.stack([RANGES[k].mean(axis=1) for k in classes])
    bounds_dim=np.stack([RANGES[k] for k in classes])
    steps=np.array([.27,37.,29.,.14,.19,.27,.32])
    cam_idx=[0,3,4,5] if mode=="center_vehicle" else list(range(7))
    lo=np.r_[center[cam_idx]-steps[cam_idx],bounds_dim[:,:,0].ravel()]
    hi=np.r_[center[cam_idx]+steps[cam_idx],bounds_dim[:,:,1].ravel()]
    pitch_index=cam_idx.index(4)
    lo[pitch_index]=max(lo[pitch_index],-.55)
    hi[pitch_index]=min(hi[pitch_index],.55)
    start=np.clip(np.r_[center[cam_idx],priors.ravel()],lo+1e-5,hi-1e-5)
    alternatives=[0.] if mode!="robust_vehicle" else [0.,-1.5,1.5]

    def decode(q):
        p=center.copy()
        p[cam_idx]=q[:len(cam_idx)]
        return p,q[len(cam_idx):].reshape(-1,3)

    def fun(q):
        p,d=decode(q)
        values=[]
        for sign in alternatives:
            ob={**batch,"anchor":batch["anchor"]+[sign,-sign*.65]}
            bb,_,_,ret=geometry(p,ob,d[ids])
            # This ± perturbation is an effective panel-registration nuisance,
            # tied to Study 80's measured pixel jitter, not a new lens parameter.
            values.append(bounds_loss(bb,batch,ret)/np.sqrt(len(alternatives)))
        delta=((p-center)/steps)*(.32 if mode=="robust_vehicle" else .16)
        scale=(bounds_dim[:,:,1]-bounds_dim[:,:,0])
        shape=((d-priors)/scale*.28).ravel()
        plane=[]
        if prior_up is not None and mode=="robust_vehicle":
            plane=.5*(unpack(p)[1]-prior_up)
        return np.concatenate([*values,delta,shape,plane])

    def solve_one(q):
        return least_squares(fun,q,bounds=(lo,hi),loss="soft_l1",f_scale=.16,max_nfev=55,x_scale="jac")

    fit=solve_one(start)
    alternative=start.copy()
    if 5 in cam_idx:
        alternative[cam_idx.index(5)] += .13
    alternative=np.clip(alternative,lo+1e-5,hi-1e-5)
    second=solve_one(alternative)
    p,d=decode(fit.x)
    p2,_=decode(second.x)
    jac=fit.jac
    singular=np.linalg.svd(jac/np.maximum(np.linalg.norm(jac,axis=0),1e-12),compute_uv=False)
    # Explicit projective scale invariance without the dimensional prior.
    scaled=p.copy();scaled[5]+=np.log(1.25)
    pred,_,_,good=geometry(p,batch,d[ids])
    scaled_pred,_,_,_=geometry(scaled,batch,1.25*d[ids])
    summaries={k:np.median(d[np.asarray(classes)==k],axis=0).tolist() for k in set(classes)}
    return {"parameters":p.tolist(),"training_observations":len(rows),"training_tracks":len(tracks),
            "dimensions_per_track_m_prior_units":{str(i):size.tolist() for i,size in zip(tracks,d)},
            "learned_class_shape_m_prior_units":summaries,"optimization_cost":float(fit.cost),
            "training_success":bool(fit.success),"nfev":fit.nfev,"normalized_jac_condition":float(singular[0]/max(singular[-1],1e-12)),
            "dimensional_gauge_test_max_px":float(np.max(np.abs(pred[good]-scaled_pred[good]))) if good.any() else None,
            "second_start_fy_delta_px":float(abs(np.exp(p[0])-np.exp(p2[0]))),
            "second_start_cost_delta":float(abs(fit.cost-second.cost)),
            "height_units_interpretable_as_metric":False}


def score(rows,p,shapes):
    batch=make_batch(rows)
    if not rows: return {"records":0},None
    dims=np.asarray([shapes.get(CLASSES[r["class"]],RANGES[CLASSES[r["class"]]].mean(axis=1)) for r in rows])
    boxes,vertices,wheels,good=geometry(p,batch,dims)
    errs=np.abs(boxes-batch["box"])
    normalized=np.linalg.norm(boxes-batch["box"],axis=1)/np.maximum(batch["box"][:,3]-batch["box"][:,1],1)
    wheel_err=[];shape_iou=[]
    for i,r in enumerate(rows):
        if not good[i]:continue
        if r.get("points") is not None:
            xy = np.asarray([k[:2] for k in r["points"][:4] if k[2]>=WHEEL_CONF])
            if len(xy)>=2:
                cost=np.linalg.norm(xy[:,None]-wheels[i],axis=2)
                u,v=linear_sum_assignment(cost)
                wheel_err.extend(cost[u,v])
        if r.get("observed_silhouette"):
            a=np.zeros((270,480),np.uint8);b=a.copy()
            poly=np.rint(r["observed_silhouette"]).astype(np.int32)
            cv.fillPoly(a,[poly],1)
            proposed=cv.convexHull(np.asarray(vertices[i],np.float32))
            if np.abs(proposed).max()>2000: continue
            cv.fillConvexPoly(b,np.rint(proposed).astype(np.int32),1)
            union=(a|b).sum()
            if union:shape_iou.append((a&b).sum()/union)
    return {"records":len(rows),"valid_projections":int(good.sum()),
            "box_edge_error_p50_px":float(np.median(errs[good])) if good.any() else None,
            "box_edge_error_p95_px":float(np.quantile(errs[good],.95)) if good.any() else None,
            "box_normalized_error_p50":float(np.median(normalized[good])) if good.any() else None,
            "independent_predicted_wheel_count":len(wheel_err),
            "wheel_proxy_p50_px":float(np.median(wheel_err)) if wheel_err else None,
            "silhouette_proxy_count":len(shape_iou),
            "silhouette_proxy_iou_p50":float(np.median(shape_iou)) if shape_iou else None}, (vertices,wheels,good)


def camera_report(rows, camera):
    K, up, height, k=unpack(camera)
    return {"K":K.tolist(),"up":up.tolist(),"relative_vehicle_prior_scale":float(height),
            "radial_effective_k1":float(k),"parameter_vector":camera.tolist()}


def view_outputs(tile, args, model_rows, val, projections):
    records=[(i,r) for i,r in enumerate(val) if r.get("points") and projections[2][i]]
    if not records:records=[(i,r) for i,r in enumerate(val) if projections[2][i]]
    if not records:return
    i,row=max(records,key=lambda it: sum(p[2]>=WHEEL_CONF for p in (it[1].get("points") or [])))
    cap=cv.VideoCapture(str(args.r79/"tracks"/f"{tile}-raw.mp4"))
    cap.set(cv.CAP_PROP_POS_FRAMES,row["frame"])
    ok,frame=cap.read();cap.release()
    if not ok:return
    q=np.rint(projections[0][i]).astype(int)
    for a,b in EDGES:cv.line(frame,q[a],q[b],(63,213,248),1,cv.LINE_AA)
    for p in row.get("points") or []:
        if p[2]>=WHEEL_CONF:cv.circle(frame,(round(p[0]),round(p[1])),3,(133,235,106),-1)
    if row.get("observed_silhouette"):
        poly=np.rint(row["observed_silhouette"]).astype(np.int32)
        cv.polylines(frame,[poly],True,(243,154,103),1,cv.LINE_AA)
    for pt in np.rint(projections[1][i]).astype(int):cv.circle(frame,pt,2,(66,162,247),-1)
    image_write(args.output/tile/"vehicle-hypothesis.png",caption(frame,"Hypothesis | silhouette and predicted landmarks"))


def run(args):
    begin=perf_counter()
    args.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    cal=load(args.r79/"calibration-both/calibration.json")["windows"]
    report79=load(args.r79/"analysis/metrics.json")["views"]
    shared=load(args.shared/"shared.json")["views"]
    out={}
    for tile in VIEWS:
        (args.output/tile).mkdir()
        rows=load(args.vehicle/f"{tile}.json")
        dev=[r for r in rows if r["window"].startswith("dev")]
        val=[r for r in rows if r["window"].startswith("val")]
        B=median_camera([r["pinhole"] for w in ("dev1","dev2") for r in cal[w][tile]])
        C=shared[tile]["C_shared_intrinsics"]
        initial=pack(C["K"],C["up"])
        Bp=pack(B["K"],B["up"])
        depth=[]
        for w in ("dev1","dev2"):
            e=report79[tile]["windows"][w]["E_depth"]
            if all(e.values()) and e["V2"]["normal_to_ai_up_deg"]<12 and e["DA3"]["normal_to_ai_up_deg"]<12:
                depth.extend(e[m]["normal_camera"] for m in ("V2","DA3"))
        depth_prior=unit(np.mean(depth,axis=0)) if depth else None
        d0=solve(dev,initial,"center_vehicle")
        d1=solve(dev,initial,"free_vehicle")
        e=solve(dev,initial,"robust_vehicle",depth_prior)
        variants={"B_dev_median":(Bp,{}),"C_dev_shared":(initial,{})}
        for name,fit in (("D_centered_vehicle",d0),("D_free_principal_vehicle",d1),("E_robust_vehicle_and_depth",e)):
            if fit:variants[name]=(np.asarray(fit["parameters"]),fit["learned_class_shape_m_prior_units"])
        scores={}
        A={}
        for w in ("val1","val2"):
            l=[j for j in val if j["window"]==w]
            cur=median_camera([j["pinhole"] for j in cal[w][tile]])
            A[w]=score(l,pack(cur["K"],cur["up"]),{})[0]
        last_pair=None
        for method,(p,shape) in variants.items():
            met,proj=score(val,p,shape)
            scores[method]={**met,**camera_report(val,p)}
            if method=="E_robust_vehicle_and_depth" or (last_pair is None and proj is not None):
                last_pair=proj
        # Fixed train estimates compared on independently sampled heldout observations;
        # model-derived silhouettes and landmarks cannot establish physical truth.
        out[tile]={"A_independent_per_val_window":A,"fixed_camera_validation":scores,
                   "D_center":d0,"D_free":d1,"E":e,
                   "E_depth_prior_used":depth_prior is not None,
                   "new_geometry_validation":"UNKNOWN",
                   "validation_vehicle_wheel_ground_truth":None,
                   "physical_3d_shape_ground_truth":None}
        if last_pair is not None:view_outputs(tile,args,rows,val,last_pair)
        dump(args.output/tile/"metrics.json",out[tile])
        print(f"{tile} | dev {len(dev)} / heldout {len(val)}",flush=True)
    dump(args.output/"metrics.json",{"views":out,"seconds":perf_counter()-begin})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("r79","shared","vehicle","output"):p.add_argument(name,type=Path)
    run(p.parse_args())
