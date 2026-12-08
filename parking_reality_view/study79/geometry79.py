"""Relative ray/plane projection, geometric evidence, and independent synthetic test."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from motion import incidence, normalized
from reconstruct import image_write, line_segments
from track import PROTOCOL


def unit(x):
    a = np.asarray(x, dtype=float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def deg(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def basis(up):
    up = unit(up)
    x = np.array([1., 0., 0.])
    x = unit(x - (x @ up)*up)
    z = unit(np.cross(up, x))
    return np.stack((x, z), axis=1)


def camera_rays(uv, K, k1=0.):
    coords = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if k1:
        xy = cv.undistortPoints(coords[None], np.asarray(K, dtype=float),
                                np.array([k1, 0., 0., 0., 0.])).reshape(-1, 2)
        return np.column_stack((xy, np.ones(len(coords))))
    return np.column_stack((coords, np.ones(len(coords)))) @ np.linalg.inv(K).T


def ground(uv, K, up, k1=0., height=1., margin=0.06):
    up = unit(up)
    rays = camera_rays(uv, K, k1)
    denom = -(rays @ up)
    valid = denom > margin
    result = np.full((len(denom), 2), np.nan)
    result[valid] = (rays[valid] * (height/denom[valid, None])) @ basis(up)
    return result


def estimate_depth_plane(uv, near, K, up):
    # Per-image inverse depth scale is arbitrary. Dividing by the median does
    # not add an offset, unlike color visualization normalization.
    rays = camera_rays(uv, K)
    near = np.asarray(near)
    valid = np.isfinite(near) & (near > 0)
    uv, rays, near = np.asarray(uv)[valid], rays[valid], near[valid]
    if len(near) < 100:
        return None
    points = rays * (np.median(near)/near[:,None])
    keep = np.all(np.isfinite(points), axis=1) & (points[:,2] <= 12)
    points, uv = points[keep], uv[keep]
    blocks = ((uv[:,0]//24+3*(uv[:,1]//24))%5)==0
    train, test = points[~blocks], points[blocks]
    if len(train)<100 or len(test)<40:
        return None
    rng = np.random.default_rng(79)
    fit = train[rng.choice(len(train), min(len(train), 1800), replace=False)]
    best = None
    tolerance = .045
    for _ in range(115):
        a,b,c = fit[rng.choice(len(fit), 3, replace=False)]
        cr = np.cross(b-a,c-a)
        if np.linalg.norm(cr)<1e-4:
            continue
        n = unit(cr)
        matches = np.abs((fit-a)@n)<tolerance
        if best is None or matches.sum()>best.sum():
            best=matches
    if best is None or best.sum()<60:
        return None
    selected = fit[best]
    center = selected.mean(axis=0)
    _,_,vh = np.linalg.svd(selected-center, full_matrices=False)
    n = vh[-1]
    n *= 1 if n @ up >= 0 else -1
    error = np.abs((test-center)@n)
    return {"normal_camera": n.tolist(), "offset_in_depth_units": float(-n@center),
            "normal_to_ai_up_deg": deg(n,up), "holdout_points": len(test),
            "heldout_inlier_fraction": float((error<tolerance).mean()),
            "heldout_median_depth_unit_error": float(np.median(error))}


def line_grid_to_pixel(vp):
    return np.array([[480,0,240],[0,480,135],[0,0,1]]) @ np.array(vp)


def structural_vertical(image, labels, K):
    column = cv.dilate((labels==3).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
    selected = []
    for line in line_segments(image):
        vector = line[1]-line[0]
        if abs(vector[1]) < max(18, 1.2*abs(vector[0])):
            continue
        x,y = np.rint(np.linspace(*line, 18)).astype(int).T
        if column[y.clip(0,269),x.clip(0,479)].mean()>=.45:
            selected.append(line)
    report = {"column_line_candidates": len(selected), "status": "UNKNOWN",
              "column_label_fraction": float((labels==3).mean())}
    if len(selected)<6:
        report["reason"]="insufficient_column_supported_segments"
        return report, selected
    # Split by distinct x bands so fragments of one column are not the test evidence
    # merely because LSD broke the same edge into pieces.
    by_band = {}
    for s in selected:
        k = int(s[:,0].mean()//26)
        old = by_band.get(k)
        if old is None or np.linalg.norm(np.diff(s,axis=0)) > np.linalg.norm(np.diff(old,axis=0)):
            by_band[k] = s
    ids=list(sorted(by_band))
    report["separated_column_bands"]=len(ids)
    if len(ids)<6:
        report["reason"]="insufficient_independent_column_bands"
        return report, selected
    fit = normalized([by_band[i] for i in ids if i not in ids[::3]])
    holdout = normalized([by_band[i] for i in ids[::3]])
    normals = np.cross(np.c_[fit[:,0],np.ones(len(fit))],np.c_[fit[:,1],np.ones(len(fit))])
    _,_,v = np.linalg.svd(normals / np.linalg.norm(normals[:,:2],axis=1,keepdims=True))
    point = v[-1]
    error = incidence(holdout, point)
    direction = unit(np.linalg.solve(np.asarray(K),line_grid_to_pixel(point)))
    direction *= -1 if direction[1]>0 else 1
    report.update(heldout_errors_deg=error.tolist(), vertical_ray_from_ai_K=direction.tolist(),
                  vp_normalized=point.tolist(),
                  status="VERTICAL_CANDIDATE" if np.max(error)<=5 else "UNKNOWN")
    return report, selected


def synthetic(out):
    out.mkdir(parents=True, exist_ok=False)
    K=np.array([[385.,0.,258.],[0.,374.,117.],[0.,0.,1.]])
    h=2.7
    # Renderer convention: independent world XYZ (right, down, forward),
    # translated to the camera center, then OpenCV Rodrigues/projectPoints.
    src=np.asarray([(x,h,z) for z in np.linspace(5,19,9) for x in np.linspace(-5,5,11)])
    rot=np.array([.30,.00,.047])
    R,_=cv.Rodrigues(rot)
    up=R @ [0.,-1.,0.]
    lens=np.array([-.085,0.,0.,0.,0.])
    pixels=cv.projectPoints(src,rot,np.zeros(3),K,lens)[0][:,0]
    visible=(pixels[:,0]>0)&(pixels[:,0]<480)&(pixels[:,1]>0)&(pixels[:,1]<270)
    targets=(src[visible]@R.T) @ basis(up) / h
    uv=pixels[visible]
    decoded=ground(uv,K,up,lens[0],margin=0)
    err=np.linalg.norm(decoded-targets,axis=1)
    Kcenter=K.copy()
    Kcenter[:2,2]=[240,135]
    shifted=ground(uv,Kcenter,up,lens[0],margin=0)
    lens_free=ground(uv,K,up,margin=0)
    reproj_world=(np.c_[decoded,np.zeros(len(decoded))][:,:2]*h) @ basis(up).T-h*up
    rayproj=cv.projectPoints(reproj_world,np.zeros(3),np.zeros(3),K,lens)[0][:,0]
    reproj=np.linalg.norm(rayproj-uv,axis=1)
    image=np.full((270,480,3),(32,40,47),np.uint8)
    for j in range(0,11,2):
        q=np.rint(pixels[j::11]).astype(np.int32)
        cv.polylines(image,[q],False,(220,221,202),1,cv.LINE_AA)
    for x,y in uv.astype(int):
        cv.circle(image,(x,y),2,(78,211,145),-1)
    image_write(out/"synthetic-parking.png",image)
    result={"visible_holdout_points":len(uv),"camera_height_world":h,"K":K.tolist(),
            "known_lens_k1":lens[0],"max_coordinate_error_camera_heights":float(err.max()),
            "median_reprojection_px":float(np.median(reproj)),"max_reprojection_px":float(reproj.max()),
            "center_assumption_median_error_camera_heights":float(np.median(np.linalg.norm(shifted-targets,axis=1))),
            "ignore_distortion_median_error_camera_heights":float(np.median(np.linalg.norm(lens_free-targets,axis=1))),
            "passed":bool(err.max() <= PROTOCOL["synthetic"]["relative_height_error_max"] and
                          reproj.max() <= PROTOCOL["synthetic"]["pixel_error_max"])}
    (out/"synthetic.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez_compressed(out/"synthetic.npz", known_world_points=src[visible], pixel_observations=uv,
                        known_ground=targets, predicted_ground=decoded, rotation_world_to_camera=R,
                        known_intrinsics=K, known_lens=lens)
    return result
