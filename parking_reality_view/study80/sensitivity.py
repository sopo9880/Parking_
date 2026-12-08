"""Camera perturbations and fixed-camera diagnostics in observed panel coordinates."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from assess import load, read_image
from collect80 import PROTOCOL, VIEWS, WINDOWS, dump
from geometry79 import ground
from reconstruct import caption, image_write, panel_quads


def angles(up):
    return np.arctan2(-up[0],-up[1]),np.arcsin(np.clip(up[2],-1,1))


def vector(roll,pitch):
    return np.array([-np.sin(roll)*np.cos(pitch),-np.cos(roll)*np.cos(pitch),np.sin(pitch)])


def stability(frames, mask):
    """Static image registration across 16 independent times."""
    sift=cv.SIFT_create(nfeatures=1100,contrastThreshold=.02)
    points=[]
    for image in frames:
        g=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        points.append(sift.detectAndCompute(g,mask.astype(np.uint8)*255))
    a,aa=points[0]
    summary=[]
    for b,bb in points[1:]:
        if aa is None or bb is None or min(len(aa),len(bb))<10:
            summary.append(None);continue
        match=cv.BFMatcher().knnMatch(aa,bb,k=2)
        good=[u for u,v in match if u.distance<.72*v.distance]
        A=np.float32([a[m.queryIdx].pt for m in good]).reshape(-1,2)
        B=np.float32([b[m.trainIdx].pt for m in good]).reshape(-1,2)
        if len(A)<12:
            summary.append(None);continue
        H,ins=cv.estimateAffinePartial2D(A,B,method=cv.RANSAC,ransacReprojThreshold=1.8)
        if H is None:
            summary.append(None);continue
        filt=ins[:,0]>0
        center=np.array([240.,135.])
        shift=np.linalg.norm(H[:,:2]@center+H[:,2]-center)
        summary.append({"matched":len(A),"inliers":int(filt.sum()),
                        "scale":float(np.hypot(H[0,0],H[0,1])),
                        "rotation_deg":float(np.degrees(np.arctan2(H[1,0],H[0,0]))),
                        "center_shift_px":float(shift),
                        "holdout_unfiltered_displacement_p50_px":float(np.median(np.linalg.norm(A-B,axis=1)))})
    return summary


def panel_remap(uv, quad, pixels):
    corners=np.float32([[0,0],[479,0],[479,269],[0,269]])
    shifted=quad+pixels*np.array([[-1,1],[1,-1],[1,1],[-1,-1]])
    source=cv.getPerspectiveTransform(corners,quad.astype(np.float32))
    changed=cv.getPerspectiveTransform(shifted.astype(np.float32),corners)
    return cv.perspectiveTransform(np.float32(uv)[None],changed@source)[0]


def summarize(ref, new):
    eligible=np.isfinite(ref).all(axis=1)
    same=eligible & np.isfinite(new).all(axis=1)
    error=np.full(len(ref),np.nan)
    error[same]=np.linalg.norm(ref[same]-new[same],axis=1)
    return {"p50":float(np.nanmedian(error)) if same.any() else None,
            "p95":float(np.nanquantile(error,.95)) if same.any() else None,
            "overlap":int(same.sum()),"invalidated":int((eligible&~same).sum())},error


def thermal(error, mask):
    v=np.full(error.shape,0,np.uint8)
    valid=np.isfinite(error)
    v[valid]=np.rint(np.clip(error[valid]/1.5,0,1)*255).astype(np.uint8)
    rgb=cv.applyColorMap(v,cv.COLORMAP_TURBO)
    rgb[~valid]=[27,29,33]
    rgb[~mask]=[13,16,20]
    return rgb


def variants(K,up,uv,quad):
    r,p=angles(up)
    S=PROTOCOL["sensitivity"]
    fv=K.copy(); fv[0,0]*=1+S["focal_fraction"];fv[1,1]*=1+S["focal_fraction"]
    pp=K.copy();pp[:2,2]+=S["principal_px"]
    center=np.array([240,135.])
    yield "focal_plus_10pct",uv,fv,up,0
    yield "principal_plus_12px_xy",uv,pp,up,0
    yield "pitch_plus_2deg",uv,K,vector(r,p+np.radians(S["pitch_deg"])),0
    yield "roll_plus_2deg",uv,K,vector(r+np.radians(S["roll_deg"]),p),0
    g=np.radians(S["gravity_combined_deg_per_axis"])
    yield "combined_gravity_tilt",uv,K,vector(r+g,p+g),0
    yield "radial_k1_plus_015",uv,K,up,S["k1_delta"]
    yield "monitor_warp",panel_remap(uv,quad,S["monitor_corner_px"]),K,up,0
    crop=S["crop_left_fraction"]
    yield "left_crop_unknown_K",(uv-[480*crop,0])/[1-crop,1],K,up,0
    for m in [-1,1]:
        yield f"digital_zoom_{m:+d}",(uv-center)*(1+m*S["zoom_fraction"])+center,K,up,0
    yield "aspect_squeeze_x",(uv-center)*[1-S["aspect_x_fraction"],1]+center,K,up,0
    yield "contact_plus_3px_y",uv+[0,S["contact_y_px"]],K,up,0


def run(args):
    started=perf_counter()
    args.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    cal=load(args.r79/"calibration-both/calibration.json")["windows"]
    old=load(args.r79/"analysis/metrics.json")
    rig=np.asarray(load(args.r77/"study77-original/metrics.json")["monitor_grid"]["grid_xy"])
    qs=dict(zip(("top_left","top_right","bottom_left","bottom_right"),panel_quads(rig)))
    report={}
    for tile in VIEWS:
        source=args.r78/"analysis"/"validation"
        left=old["views"][tile]["windows"]["val1"]["B_pinhole"]
        right=old["views"][tile]["windows"]["val2"]["B_pinhole"]
        with np.load(source/"val1"/tile/"reconstruction.npz") as x,np.load(source/"val2"/tile/"reconstruction.npz") as y:
            domain=x["visible"]&y["visible"]
            floor=domain&x["semantic_floor"]&y["semantic_floor"]
        pix=np.indices(domain.shape)[::-1].reshape(2,-1).T.astype(float)
        KK=np.asarray(left["K"]);u=left["up"]
        reference=ground(pix,KK,u)
        other=ground(pix,right["K"],right["up"])
        obs,base_error=summarize(reference[floor.ravel()],other[floor.ravel()])
        _,heat=summarize(reference,other)
        images=[caption(thermal(heat.reshape(domain.shape),floor),"VAL1 vs VAL2 | common floor | 0 to 1.5 heights")]
        entries={}
        arrays={"validation_transfer":heat.reshape(domain.shape),"shared_floor":floor}
        for name,uv,K,up,k in variants(KK,u,pix,qs[tile]):
            result=ground(uv,K,up,k)
            entries[name],_=summarize(reference[floor.ravel()],result[floor.ravel()])
            _,delta=summarize(reference,result)
            arrays[name]=delta.reshape(domain.shape)
            images.append(caption(thermal(delta.reshape(domain.shape),floor),name))
        while len(images)%3: images.append(np.zeros_like(images[0]))
        contact=arrays["contact_plus_3px_y"]
        ray=np.column_stack((pix,np.ones(len(pix))))@np.linalg.inv(KK).T
        margin=-(ray@u).reshape(domain.shape)
        bins=((.06,.12),(.12,.22),(.22,1))
        strata=[]
        for lo,hi in bins:
            a=contact[floor&(margin>=lo)&(margin<hi)]
            strata.append({"down_ray_bounds":[lo,hi],"n":int(np.isfinite(a).sum()),
                           "contact_3px_sensitivity_p95":float(np.nanquantile(a,.95)) if np.isfinite(a).any() else None})
        cap=cv.VideoCapture(str(args.r79/"tracks"/f"{tile}-raw.mp4"))
        frames=[]
        try:
            for window,a,b in WINDOWS:
                for row in cal[window][tile]:
                    cap.set(cv.CAP_PROP_POS_FRAMES,round(row["seconds"]*2))
                    ok,f=cap.read()
                    if ok: frames.append(f)
        finally:
            cap.release()
        static=domain & ~floor
        motion=stability(frames,static)
        target=args.output/tile;target.mkdir()
        image_write(target/"sensitivity.png",np.vstack([np.hstack(images[i:i+3]) for i in range(0,len(images),3)]))
        image_write(target/"validation-transfer.png",images[0])
        np.savez_compressed(target/"sensitivity.npz",**arrays)
        report[tile]={"fixed_camera_static_registration":motion,"common_visible":int(domain.sum()),
                      "common_semantic_floor":int(floor.sum()),"transfer_floor_only":obs,
                      "perturbations":entries,"horizon_strata":strata}
    dump(args.output/"metrics.json",{"views":report,"seconds":perf_counter()-started,
                                      "scale":"relative camera heights, 1.5 upper limit in PNG"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("r77","r78","r79","output"): p.add_argument(name,type=Path)
    run(p.parse_args())
