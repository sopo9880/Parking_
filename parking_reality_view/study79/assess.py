"""Assess methods A–F without publishing unverified camera geometry as real."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from calibrate import line_from_camera
from geometry79 import (basis, camera_rays, deg, estimate_depth_plane, ground, line_grid_to_pixel,
                        structural_vertical, synthetic, unit)
from motion import read_tracks, track_segments, vanishing_groups
from reconstruct import caption, image_write, line_segments
from track import FPS, PROTOCOL, VIEWS


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def read_image(path):
    image = cv.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not load {path.name}")
    return image


def aggregate(rows, key):
    group = [r[key] for r in rows]
    K = np.median([g["K"] for g in group],axis=0)
    up = unit(np.mean([r["up"] for r in group],axis=0))
    f = [g["K"][1][1] for g in group]
    return {"K": K.tolist(),"up": up.tolist(),"median_fy": float(np.median(f)),
            "fy_min_max": [min(f),max(f)],"gravity_max_deviation_deg": max(deg(g["up"],up) for g in group),
            "median_pitch_deg": float(np.median([g["pitch_deg"] for g in group])),
            "median_roll_deg": float(np.median([g["roll_deg"] for g in group])),
            "median_vfov_deg": float(np.median([g["vfov_deg"] for g in group])),
            "center_px": K[:2,2].tolist(),
            "horizon": line_from_camera(K,up)}


def lines_supported(image, mask):
    output = []
    for entry in line_segments(image):
        if np.linalg.norm(entry[1]-entry[0]) < 22:
            continue
        x,y = np.rint(np.linspace(*entry,20)).astype(int).T
        if mask[y.clip(0,269),x.clip(0,479)].mean() >= .9:
            output.append(entry)
    return output


def point_cloud(image, depth, visible, K, up):
    y,x=np.indices(depth.shape)
    selected=visible & np.isfinite(depth) & (depth>0)&(x%6==0)&(y%6==0)
    pix=np.column_stack((x[selected],y[selected]))
    inv=depth[selected]
    if len(inv)<60:
        raise ValueError("Insufficient observed positive depths")
    colors=image[selected][:,::-1].copy()
    pts=camera_rays(pix,K)*(np.median(inv)/inv[:,None])
    keep = pts[:,2]<9
    # Separate camera-local med-depth units for a point cloud. No co-registration to heights.
    right_forward=basis(up)
    xy=pts[keep] @ right_forward
    height=pts[keep] @ up
    return np.c_[xy[:,0],height,xy[:,1]],colors[keep]


def write_cloud(path, pts, rgb):
    header = ("ply\nformat ascii 1.0\ncomment experimental monocular relative depth\n"
              f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("w",encoding="ascii") as handle:
        handle.write(header)
        np.savetxt(handle,np.c_[pts,rgb],fmt=["%.5f"]*3+["%d"]*3)


def overlay(image, K, up):
    image = image.copy()
    line=line_from_camera(K,up)
    if line and abs(line[1])>.01:
        y=[round(-(line[0]*x+line[2])/line[1]) for x in (0,479)]
        ok,a,b=cv.clipLine((0,0,480,270),(0,y[0]),(479,y[1]))
        if ok:
            cv.line(image,a,b,(74,214,249),2,cv.LINE_AA)
        cv.putText(image, f"Model horizon at panel center: {-(line[0]*240+line[2])/line[1]:.0f}px",
                   (10,20),cv.FONT_HERSHEY_SIMPLEX,.43,(66,230,253),1,cv.LINE_AA)
    center=np.asarray([240.,135.])
    delta=(np.asarray(K)@up)[:2] - center*up[2]
    target=tuple(np.rint(center+35*unit(delta)).astype(int))
    cv.arrowedLine(image,(240,135),target,(71,244,139),2,tipLength=.25)
    return image


def motion_overlay(img, segments, fit):
    frame=img.copy()
    for s in segments:
        a,b=np.rint(s["line"]).astype(int)
        color=((43*s["id"]+80)%166+80,(67*s["id"]+90)%166+80,(29*s["id"]+117)%166+80)
        cv.arrowedLine(frame,a,b,color,1,cv.LINE_AA,tipLength=.18)
    shown=0
    for item in fit["families"]:
        vp=line_grid_to_pixel(item["vp_normalized"])
        if abs(vp[2])<1e-6:
            continue
        x,y=np.rint(vp[:2]/vp[2]).astype(int)
        if 0<=x<480 and 0<=y<270:
            cv.circle(frame,(x,y),6,(97,237,253),2,cv.LINE_AA)
            shown+=1
    cv.putText(frame,f"Straight fragments: {len(segments)} | VP in view: {shown}",(10,20),
               cv.FONT_HERSHEY_SIMPLEX,.47,(214,238,253),1,cv.LINE_AA)
    return frame


def map_frame(image, evidence_uv, plane_xy, lines_uv, K, up, reference=None):
    ok=np.isfinite(plane_xy).all(axis=1)
    if ok.sum()<60:
        return None
    mid=np.median(plane_xy[ok],axis=0)
    # Cap the display extent. Preserve the actual relative geometry in the NPZ.
    safe=ok & (np.linalg.norm(plane_xy-mid,axis=1)<10)
    if safe.sum()<60:
        return None
    lo,hi=np.quantile(plane_xy[safe],[.015,.985],axis=0)
    upper=max(np.max(hi-lo),1e-5)
    scale=375/upper
    shift=np.array([240.,225.])-scale*np.array([(hi[0]+lo[0])/2,-(hi[1]+lo[1])/2])
    if reference is not None:
        scale, shift = reference
    canvas=np.full((450,480,3),(24,27,31),np.uint8)
    pixels=np.rint(plane_xy[safe]*[scale,-scale]+shift).astype(int)
    cols=image[evidence_uv[safe,1],evidence_uv[safe,0]]
    x,y = pixels.T
    shown=(x>=0)&(x<480)&(y>=0)&(y<450)
    canvas[y[shown],x[shown]]=cols[shown]
    for uv in lines_uv:
        g=ground(uv,K,up)
        if np.all(np.isfinite(g)) and np.max(np.linalg.norm(g-mid,axis=1))<12:
            pts=np.rint(g*[scale,-scale]+shift).astype(int)
            cv.line(canvas,*pts,(59,192,238),1,cv.LINE_AA)
    cv.putText(canvas,"EXPERIMENTAL | camera height = 1",(9,19),
               cv.FONT_HERSHEY_SIMPLEX,.48,(195,218,246),1,cv.LINE_AA)
    return canvas,scale,shift


def window_evidence(args, row, tile, tracks, calibration, previous):
    window,a,b=row
    phase="dev" if window.startswith("dev") else "validation"
    base=args.study78/"analysis"/phase/window/tile
    raw=args.study78/"results"/phase/window/tile
    image=read_image(base/"static-background.png")
    with np.load(base/"reconstruction.npz",allow_pickle=False) as rasters:
        visible, floor, labels = (rasters[k] for k in ("visible","semantic_floor","labels"))
        fused=rasters["fused_floor"].copy()
    with np.load(raw/"observations.npz",allow_pickle=False) as obs:
        p=len(obs["rgb"])//2
        raw_frame=obs["rgb"][p]
        d=obs["near_da3"][p]; v=obs["near_v2"][p]
        per_frame=(obs["vehicle_motion"][p]==0)&(obs["semantic"][p]!=6)
    obs=calibration[window][tile]
    summary=aggregate(obs,"pinhole")
    radial=aggregate(obs,"radial")
    k1=np.array([r["radial"]["k1"] for r in obs])
    K,up=np.array(summary["K"]),np.array(summary["up"])
    sliced={i:[r for r in rows if a<=r["frame"]/FPS<b] for i,rows in tracks.items()}
    sliced={k:v for k,v in sliced.items() if v}
    seg,turn,stalls=track_segments(sliced)
    groups=vanishing_groups(seg)
    available=[p for p in groups["families"] if p["supported"]]
    for item in available:
        ray=unit(np.linalg.solve(K,line_grid_to_pixel(item["vp_normalized"])))
        item["angle_to_ai_horizon_deg"]=abs(90-deg(ray,up))
    columns, column_edges=structural_vertical(image,labels,K)
    columns["angle_to_ai_up_deg"]=(deg(columns["vertical_ray_from_ai_K"],up)
                                    if "vertical_ray_from_ai_K" in columns else None)
    lines=lines_supported(image,floor)
    yy,xx=np.indices(floor.shape)
    dep_mask=floor & per_frame & (xx%3==0)&(yy%3==0)
    uv=np.column_stack((xx[dep_mask],yy[dep_mask]))
    planes={name:estimate_depth_plane(uv,data[dep_mask],K,up) for name,data in [("DA3",d),("V2",v)]}
    plane_agreement=deg(planes["DA3"]["normal_camera"],planes["V2"]["normal_camera"]) if all(planes.values()) else None
    sensitive={}
    for key in ("asymmetric_crop","horizontal_squeeze"):
        compare=obs[0][key]
        orig=obs[0]["pinhole"]
        sensitive[key]={"delta_fy_fraction":float(compare["K_on_base_grid"][1][1]/orig["K"][1][1]-1),
                        "delta_up_deg":deg(compare["up"],orig["up"]),
                        "shift_px":(np.array(compare["K_on_base_grid"])[:2,2]-np.array(orig["K"])[:2,2]).tolist()}
    report={"A_study78":previous["B"],"B_pinhole":summary,"B_radial":radial,
            "B_radial_k1_range":[float(k1.min()),float(k1.max())],"B_crop_aspect_sensitivity":sensitive,
            "C_motion":groups,"C_tracks":len(sliced),"C_straight_fragments":len(seg),
            "C_turn_cues":len(turn),"C_transition_cues":len(stalls),
            "C_detection_contact_valid_fraction":float(sum(r["contact"] is not None for t in sliced.values() for r in t)/
                                                        max(1,sum(map(len,sliced.values())))),
            "D_structure":columns,"D_floor_line_candidates":len(lines),"E_depth":planes,
            "E_depth_normal_agreement_deg":plane_agreement,
            "visible_pixels":int(visible.sum()),"floor_pixels_C":int(floor.sum()),"floor_pixels_D":int(fused.sum()),
            "unknown_observation_fraction":float((~visible).mean()),
            "independent_physical_reprojection_px":None,"tracking_accuracy":None}
    if "perspective_fields" in obs[0]:
        report["B_perspective_fields_uncentered"]=aggregate(obs,"perspective_fields")
    dest=args.output/tile/window
    dest.mkdir(parents=True)
    sample=read_image(args.calibration/f"{tile}-{window}.png")
    image_write(dest/"calibration.png",overlay(sample,K,up))
    image_write(dest/"trajectories.png",motion_overlay(sample,seg,groups))
    edges=image.copy()
    for line in lines:
        p0,p1=np.rint(line).astype(int)
        cv.line(edges,p0,p1,(47,171,231),1,cv.LINE_AA)
    for line in column_edges:
        p0,p1=np.rint(line).astype(int)
        cv.line(edges,p0,p1,(203,123,219),2,cv.LINE_AA)
    image_write(dest/"structure.png",caption(edges,"Floor and column line proposals"))
    save(dest/"motion.json",{"straight_segments":seg,"turn_cues":turn,"stop_departure_cues":stalls})

    coords=ground(uv,K,up,margin=PROTOCOL["gate"]["min_ray_down_margin"])
    report["candidate_projected_floor_fraction_of_panel"]=float(
        (np.isfinite(coords).all(axis=1).sum()/max(1,len(uv)))*floor.mean())
    if window=="val2":
        p_cloud,c_cloud=point_cloud(raw_frame,d,visible&per_frame,K,up)
        write_cloud(dest/"relative-cloud.ply",p_cloud,c_cloud)
        render_mask = floor & per_frame
        render_uv = np.column_stack((xx[render_mask], yy[render_mask]))
        render_coords = ground(render_uv, K, up)
        viewport=map_frame(image,render_uv,render_coords,lines,K,up)
        np.savez_compressed(dest/"relative-floor.npz", image_uv=render_uv, relative_XZ=render_coords, K=K, up=up,
                            evidence_source="C_semantic_floor_and_sample_visibility")
        assets={"cloud":np.round(np.c_[p_cloud,c_cloud],4).tolist(),
                "normalized_height":1.0, "K":K.tolist(),"up":up.tolist()}
        depth_compare=[]
        hypotheses = [("GeoCalib", K, up)]
        hypotheses += [(label, K, plane["normal_camera"]) for label, plane in planes.items() if plane]
        pf = report.get("B_perspective_fields_uncentered")
        if pf:
            hypotheses.append(("Perspective Fields", pf["K"], pf["up"]))
        shared_display = viewport[1:] if viewport is not None else None
        for label,intrinsics,normal in hypotheses:
            alternate=ground(render_uv,intrinsics,normal)
            hypothesis=map_frame(image,render_uv,alternate,[],intrinsics,normal,reference=shared_display)
            if hypothesis:
                depth_compare.append(caption(cv.resize(hypothesis[0],(320,300)),label+" floor hypothesis"))
        if depth_compare:
            image_write(dest/"floor-hypotheses.png",np.hstack(depth_compare))
        if viewport:
            image_write(dest/"topview-candidate.png",viewport[0])
            assets["view_scale"]=viewport[1]
            assets["view_origin"]=viewport[2].tolist()
            available = np.flatnonzero(np.isfinite(render_coords).all(axis=1))
            asset_indices=np.random.default_rng(79).choice(available, min(4500,len(available)), replace=False)
            assets["floor"]=np.round(render_coords[asset_indices],4).tolist()
        save(dest/"scene.json",assets)
    save(dest/"metrics.json",report)
    return report, floor, fused, visible


def compare(left,right):
    l,r=left[0]["B_pinhole"],right[0]["B_pinhole"]
    common=left[3]&right[3]
    v,u=np.indices(common.shape)
    pts=np.column_stack((u[common][::8],v[common][::8]))
    ground1,ground2=[ground(pts,x["K"],x["up"]) for x in (l,r)]
    eligible=np.isfinite(ground1).all(axis=1)&np.isfinite(ground2).all(axis=1)
    transfer=np.linalg.norm(ground1[eligible]-ground2[eligible],axis=1)
    counts={"common_observed":int(common.sum()),"full_frame_pixels":common.size}
    for m,i in (("C",1),("D",2)):
        one,two=left[i]&common,right[i]&common
        union=int((one|two).sum())
        counts[m]={"left_full_count":int(left[i].sum()),"right_full_count":int(right[i].sum()),
                   "intersection_common":int((one&two).sum()),"union_common":union,
                   "iou_common":float((one&two).sum()/union) if union else None}
    return {**counts,"focal_delta_fraction":abs(l["median_fy"]-r["median_fy"])/float(np.mean([l["median_fy"],r["median_fy"]])),
            "ground_hypothesis_distance_p50_p95_heights":np.quantile(transfer,[.5,.95]).tolist() if len(transfer) else None,
            "gravity_delta_deg":deg(l["up"],r["up"]),"shared_valid_probe_points":len(transfer)}


def decide(outputs,comparisons, synth):
    limits=PROTOCOL["gate"]
    stable=all(c["focal_delta_fraction"]<=limits["max_focal_fraction_range"] and
               c["gravity_delta_deg"]<=limits["max_gravity_spread_deg"] and
               c["ground_hypothesis_distance_p50_p95_heights"] and
               c["ground_hypothesis_distance_p50_p95_heights"][1]<=limits["max_cross_window_transfer_relative_height"]
               for c in comparisons)
    motion=all(v[0]["C_motion"].get("independent_direction_pairs") and
               sum(f.get("angle_to_ai_horizon_deg",90)<=limits["max_vp_to_horizon_deg"]
                   for f in v[0]["C_motion"]["families"] if f["supported"])>=limits["require_motion_families"]
               for v in outputs)
    columns=all(v[0]["D_structure"]["status"]=="VERTICAL_CANDIDATE" and
                v[0]["D_structure"]["angle_to_ai_up_deg"]<=limits["max_structural_vertical_normal_deg"]
                for v in outputs)
    depth=all(v[0]["E_depth_normal_agreement_deg"] is not None and
              v[0]["E_depth_normal_agreement_deg"]<=limits["max_depth_normal_deg"] and
              all(f["normal_to_ai_up_deg"]<=limits["max_depth_normal_deg"] and
                  f["heldout_inlier_fraction"]>=.65 for f in v[0]["E_depth"].values()) for v in outputs)
    same_floor=all(c["C"]["iou_common"] is not None and c["C"]["iou_common"]>=.68 and
                   c["common_observed"] >= .25*c["full_frame_pixels"] for c in comparisons)
    criteria={"synthetic_passed":synth["passed"],"AI_stable":bool(stable),
              "two_track_directions_agree":bool(motion),"column_gravity_agrees":bool(columns),
              "depth_agrees":bool(depth),"common_floor_observation":bool(same_floor)}
    return {"state":"VERIFIED_RELATIVE" if all(criteria.values()) else "RELATIVE_CANDIDATE",
            "checks":criteria,"metric_ground":None,
            "candidate_choice":"GeoCalib pinhole and horizontal ground relative to gravity",
            "verified_coordinate_promotion":all(criteria.values())}


def run(args):
    start=perf_counter()
    args.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    synth=synthetic(args.output/"synthetic")
    tracks=read_tracks(args.tracks/"observations.jsonl")
    calib=load(args.calibration/"calibration.json")
    previous={p:load(args.study78/"analysis"/f"{p}-metrics.json")["views"] for p in ("dev","validation")}
    report={"synthetic":synth,"tracking":load(args.tracks/"tracking.json"),
            "calibration_run_seconds":calib["elapsed_seconds"],"calibration_models":calib["models"],
            "views":{}}
    for tile in VIEWS:
        windows=[window_evidence(args,w,tile,tracks[tile],calib["windows"],
                                 previous["dev" if w[0].startswith("dev") else "validation"][tile][w[0]])
                 for w in PROTOCOL["windows"]]
        pairs=[compare(windows[i],windows[j]) for i,j in [(0,1),(2,3),(0,2),(1,3)]]
        report["views"][tile]={"windows":{w[0]:r[0] for w,r in zip(PROTOCOL["windows"],windows)},
                               "temporal_pairs":dict(zip(("DEV1_DEV2","VAL1_VAL2","DEV1_VAL1","DEV2_VAL2"),pairs)),
                               "F_fusion_gate":decide(windows,pairs,synth)}
        print(f"{tile} | A-F evaluated | {perf_counter()-start:.1f}s",flush=True)
    report["assessment_seconds"]=perf_counter()-start
    save(args.output/"metrics.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("tracks","calibration","study78","output"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
