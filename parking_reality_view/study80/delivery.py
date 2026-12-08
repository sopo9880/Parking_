"""Assemble independently togglable Physical and Functional Reality View outputs."""
import argparse
import json
from pathlib import Path
from shutil import copy2
from time import perf_counter

import cv2 as cv
import numpy as np

from assess import load, read_image
from collect80 import VIEWS, dump, median_camera
from functional import associate, plot_graph, point
from geometry79 import deg, ground
from playback import encode
from reconstruct import caption, image_write


def compare_split(left,right,probes):
    aa,bb = [ground(probes,x["K"],x["up"]) for x in (left,right)]
    good = np.isfinite(aa).all(axis=1)&np.isfinite(bb).all(axis=1)
    return {"focal_difference_fraction":abs(left["K"][1][1]-right["K"][1][1])/np.mean([left["K"][1][1],right["K"][1][1]]),
            "gravity_difference_deg":deg(left["up"],right["up"]),
            "probe_count":int(good.sum()),
            "same_heldout_ray_difference_p95_camera_heights":float(np.quantile(np.linalg.norm(aa[good]-bb[good],axis=1),.95)) if good.any() else None}


def view_coords(rows,K,up,k1):
    ip=[]
    for frame, rr in enumerate(rows):
        for row in rr:
            if row["contact"] is not None:
                ip.append((frame,row["id"],row["contact"]))
    if not ip:return {}
    pts=ground([r[2] for r in ip],K,up,k1)
    return {(f,j):np.round(z,4).tolist() for (f,j,_),z in zip(ip,pts)
            if np.isfinite(z).all() and np.linalg.norm(z)<17}


def physical_floor(args,tile,method,base,out):
    with np.load(args.r78/"analysis/validation/val2"/tile/"reconstruction.npz",allow_pickle=False) as r:
        mask=r["semantic_floor"]
        y,x=np.nonzero(mask)
        uv=np.column_stack((x,y))
    K,up,k=method["K"],method["up"],method["radial_effective_k1"]
    floor=ground(uv,K,up,k)
    good=np.isfinite(floor).all(axis=1)&(np.linalg.norm(floor,axis=1)<17)
    if good.sum()<100:return [],None
    q=floor[good];src=uv[good]
    lo,hi=np.quantile(q,[.02,.98],axis=0)
    factor=210/max(np.max(hi-lo),1e-5)
    shift=np.array([240,149])-factor*(lo+hi)/2*[1,-1]
    xy=np.rint(q*factor*[1,-1]+shift).astype(int)
    px,py=xy.T
    mask=(px>=0)&(py>=0)&(px<480)&(py<270)
    bg=np.full((270,480,3),[25,29,36],np.uint8)
    bg[py[mask],px[mask]]=base[src[mask,1],src[mask,0]]
    image_write(out/"physical-candidate.png",caption(bg,"UNVERIFIED | relative ground hypothesis"))
    idx=np.random.default_rng(80).choice(len(q),size=min(3800,len(q)),replace=False)
    return np.round(q[idx],4).tolist(),(bg,factor,shift)


def prep_frames(replay,graph,physical):
    packed=[]
    for frame,rr in enumerate(replay):
        packed.append([[r["id"],r["box"],point(r),r["provenance"]!="observed",associate(r,graph),
                        physical.get((frame,r["id"])) if r["provenance"]=="observed" else None]
                       for r in rr])
    return packed


def choose(replay,default):
    candidates=[i for i,rows in enumerate(replay) if any(r["provenance"]!="observed" for r in rows)]
    return max(0,candidates[0]/2-5) if candidates else default


def demo(src,dest,replay,g,graph_img,plane,start):
    cap=cv.VideoCapture(str(src))
    frame0=int(round(start*2))
    cap.set(cv.CAP_PROP_POS_FRAMES,frame0)
    raw=dest/"preview-intermediate.mp4"
    writer=cv.VideoWriter(str(raw),cv.VideoWriter_fourcc(*"mp4v"),8,(1440,300))
    if not writer.isOpened():raise OSError("Unable to open MP4 writer")
    try:
        for i in range(frame0,min(len(replay),frame0+36)):
            ok,original=cap.read()
            if not ok:break
            functionality=graph_img.copy()
            physical=plane[0].copy() if plane else np.full_like(original,40)
            for ident,box,pos,inferred,node,uv in replay[i]:
                x,y,u,v=np.rint(box).astype(int)
                color=(73,167,250) if inferred else (103,220,159)
                if not inferred:
                    cv.rectangle(original,(x,y),(u,v),color,1)
                floor_xy=tuple(np.rint(pos).astype(int))
                cv.circle(functionality,floor_xy,5,color,2 if inferred else -1)
                cv.putText(functionality,str(ident),(floor_xy[0]+6,floor_xy[1]),0,.39,color,1,cv.LINE_AA)
                if uv and plane:
                    p=tuple(np.rint(np.array(uv)*plane[1]*[1,-1]+plane[2]).astype(int))
                    if 2<p[0]<478 and 2<p[1]<268:
                        cv.drawMarker(physical,p,(92,206,242),cv.MARKER_DIAMOND,8,1,cv.LINE_AA)
            stack=np.hstack((caption(original,f"CCTV | t={i/2:.1f}s | 2 samples/s"),
                             caption(functionality,"FUNCTIONAL | green observed / orange inferred"),
                             caption(physical,"PHYSICAL | unverified relative ground")))
            stack=cv.copyMakeBorder(stack,0,5,0,0,cv.BORDER_CONSTANT,value=(20,20,23))
            for _ in range(4):writer.write(stack)
    finally:
        cap.release()
        writer.release()
    encode(raw,dest/"simultaneous.mp4")
    raw.unlink()


def run(args):
    tick=perf_counter()
    args.output.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(4)
    R=args.r80
    calibration=load(args.r79/"calibration-both/calibration.json")["windows"]
    old=load(args.r79/"analysis/metrics.json")["views"]
    shared=load(R/"shared-disjoint/shared.json")["views"]
    functional=load(R/"topology/metrics.json")["views"]
    joint=load(R/"joint/metrics.json")["views"]
    histories=load(R/"historical-count-evaluation.json")["views"]
    sensitivity=load(R/"sensitivity/metrics.json")["views"]
    original_source=load(args.r79/"viewer/playback-metrics.json")
    package={}
    summary={}
    for tile in VIEWS:
        dest=args.output/tile;dest.mkdir()
        with np.load(args.r78/"analysis/validation/val1"/tile/"reconstruction.npz",allow_pickle=False) as a,              np.load(args.r78/"analysis/validation/val2"/tile/"reconstruction.npz",allow_pickle=False) as b:
            mask=a["semantic_floor"]&b["semantic_floor"]
            y,x=np.nonzero(mask)
            probes=np.column_stack((x,y))[::7]
        B=[median_camera([r["pinhole"] for r in calibration[n][tile]]) for n in ("dev1","dev2")]
        C=[shared[tile]["dev_disjoint_fits"][n] for n in ("dev1","dev2")]
        disjoint={"B_independent_dev_medians":compare_split(*B,probes),
                  "C_independent_dev_shared_fits":compare_split(*C,probes)}
        options=joint[tile]["fixed_camera_validation"]
        method="E_robust_vehicle_and_depth" if "E_robust_vehicle_and_depth" in options else "C_dev_shared"
        params=options[method]
        graph=load(R/"topology"/tile/"graph.json")
        replay=load(R/"topology"/tile/"replay.json")
        base=read_image(args.r78/"analysis/validation/val2"/tile/"static-background.png")
        floor,plane=physical_floor(args,tile,params,base,dest)
        xy=view_coords(replay,params["K"],params["up"],params["radial_effective_k1"])
        frames=prep_frames(replay,graph,xy)
        source=args.r79/"viewer"/tile/"sampled-cctv.mp4"
        copy2(source,dest/"sampled-cctv.mp4")
        b=read_image(args.r78/"analysis/dev/dev2"/tile/"static-background.png")
        graph_img=plot_graph(b,graph)
        image_write(dest/"functional-graph.png",caption(graph_img,"Image-space observations and candidate relations"))
        for a,filename in ((R/"joint"/tile,"vehicle-hypothesis.png"),(R/"sensitivity"/tile,"validation-transfer.png"),
                           (R/"sensitivity"/tile,"sensitivity.png"),(R/"topology"/tile,"unknown.png")):
            if (a/filename).exists():copy2(a/filename,dest/filename)
        start=choose(replay,original_source[tile]["demo_start_seconds"])
        demo(source,dest,frames,graph,graph_img,plane,start)
        overlay=read_image(dest/"unknown.png")[:,:,0]>0
        ys,xs=np.nonzero(overlay[::6,::6])
        package[tile]={"graph":graph,"frames":frames,"floor":floor,"start":start,
                       "unknown":np.c_[xs*6,ys*6].tolist(),"physical":"UNKNOWN","method":method}
        summary[tile]={"physical_verified":False,"status":"RELATIVE_CANDIDATE_ONLY",
                       "inherited_validation_transfer_p95":old[tile]["temporal_pairs"]["VAL1_VAL2"]["ground_hypothesis_distance_p50_p95_heights"][1],
                       "joint_dev_split_diagnostics":disjoint,"physical_proxy":options,
                       "vehicle_shape_scale_gauge":joint[tile]["E"]["dimensional_gauge_test_max_px"] if joint[tile]["E"] else None,
                       "functional":{k:v for k,v in functional[tile].items() if k!="events"},
                       "historical_count":{k:v for k,v in histories[tile].items() if k!="samples"},
                       "demo_start_seconds":start}
        print(f"Finished viewer and demo: {tile}",flush=True)
    page=Path(__file__).with_name("viewer80.html").read_text(encoding="utf-8")
    (args.output/"viewer.html").write_text(page.replace("/*PAYLOAD*/",json.dumps(package,separators=(",",":"),allow_nan=False)
                                                               .replace("<","\\u003c")),encoding="utf8")
    dump(args.output/"summary.json",{"views":summary,"merged_artifacts_seconds":perf_counter()-tick,
                                      "qualification":"physical gate unchanged at 0.30 camera heights"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("r78","r79","r80","output"):p.add_argument(name,type=Path)
    run(p.parse_args())
