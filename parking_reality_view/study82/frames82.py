"""Extract declared frame samples and audit the native monitor coordinate footprint."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
from reconstruct import panel_quads,warp_tiles
from track import VIEWS,video_frames

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
INDICES=(0,2,3)
DEMO=2040
DEMO_END=2080


def save(path,item):
    path.write_text(json.dumps(item,indent=2,allow_nan=False),encoding="utf-8")


def selections():
    dev={2*t for t in RULE["sampling"]["screen_DEV_seconds"]}
    heldout=set(range(1300,2461,10))
    demo=set(range(DEMO,DEMO_END))
    display=dev|heldout|demo
    return display,{x-j for x in display for j in range(5)}


def native_frames(video):
    args=["ffmpeg","-nostdin","-v","error","-hwaccel","cuda","-hwaccel_output_format","cuda",
          "-i",str(video),"-t","1230.5","-map","0:v:0","-an","-sn","-dn","-vf",
          "hwdownload,format=p010le,fps=2:start_time=0,format=bgr24","-threads","2","-f","rawvideo","pipe:1"]
    shape=(1080,1920,3)
    with subprocess.Popen(args,stdout=subprocess.PIPE) as process:
        try:
            while raw:=process.stdout.read(np.prod(shape)):
                if len(raw)!=np.prod(shape):
                    raise OSError("Incomplete native frame")
                yield np.frombuffer(raw,np.uint8).reshape(shape)
            if process.wait():
                raise OSError("FFmpeg native CUDA decode failed")
        finally:
            if process.poll() is None:
                process.kill()


def geometry(quad):
    outer=np.asarray(quad,np.float32)*2
    width=int(round(np.linalg.norm(outer[[1,2]]-outer[[0,3]],axis=1).mean()))
    height=int(round(np.linalg.norm(outer[[3,2]]-outer[[0,1]],axis=1).mean()))
    dims=(width,height)
    dst=np.asarray([[-.02,-.05],[1.02,-.05],[1.02,1.02],[-.02,1.02]],np.float32)*dims
    H=cv.getPerspectiveTransform(outer,dst.astype(np.float32))
    inv=np.linalg.inv(H)
    points=np.array([[[x,y],[x+1,y],[x,y+1]] for y in np.linspace(0,height-2,7)
                      for x in np.linspace(0,width-2,9)],np.float32)
    xy=cv.perspectiveTransform(points,inv)
    A=np.stack((xy[:,1]-xy[:,0],xy[:,2]-xy[:,0]),axis=2)
    scale=np.linalg.svd(A,compute_uv=False)
    meta={"quad_native_source_pixels":outer.tolist(),"quad_area_native_px2":cv.contourArea(outer),
          "output_native":dims,"R77_output":[480,270],"affine_native_sample_scale_p05_p50_p95":
          np.quantile(scale,[.05,.5,.95],axis=0).tolist(),"R77_output_pixels_over_source_quad_area":
          480*270/cv.contourArea(outer),"source_grid_to_R77_perspective":True}
    return H,dims,meta


def image_write(path,im):
    ok,buf=cv.imencode(".png",im,[cv.IMWRITE_PNG_COMPRESSION,2])
    if not ok:
        raise OSError(path)
    buf.tofile(path)


def image_read(path):
    return cv.imdecode(np.fromfile(path,np.uint8),cv.IMREAD_COLOR)


def frame_file(root,t,kind,tile):
    return root/tile/f"{t:04}_{kind}.png"


def preprocess_main(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    for tile in VIEWS:
        (out/tile).mkdir()
    grid=np.asarray(json.loads(args.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    geometry_by_tile={tile:geometry(panel_quads(grid)[idx]) for tile,idx in zip(VIEWS,INDICES)}
    display,recent=selections()
    latest={tile:deque(maxlen=5) for tile in VIEWS}
    quality={tile:[] for tile in VIEWS}
    run_start=perf_counter()
    with args.video.open("rb") as h:
        sha=hashlib.file_digest(h,"sha256").hexdigest()
    streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_streams",
                                                "-show_format","-of","json",str(args.video)]))
    streams["format"].pop("filename",None)
    for i,(native,reduced) in enumerate(zip(native_frames(args.video),video_frames(args.video,1230.5,"cuda"),strict=True)):
        if i not in recent:
            continue
        small=warp_tiles(reduced,grid) if i in display else []
        for tile,idx in zip(VIEWS,INDICES):
            H,dims,meta=geometry_by_tile[tile]
            corrected=cv.warpPerspective(native,H,dims,flags=cv.INTER_LINEAR)
            latest[tile].append((i,corrected))
            if i not in display:
                continue
            for j,frame in latest[tile]:
                image_write(frame_file(out,j,"native",tile),frame)
            image_write(frame_file(out,i,"r77",tile),small[idx])
            q=np.asarray(meta["quad_native_source_pixels"])
            x,y,w,h=cv.boundingRect(q.astype(np.float32))
            raw=native[max(0,y):y+h,max(0,x):x+w].copy()
            segment=np.zeros(raw.shape[:2],np.uint8)
            cv.fillConvexPoly(segment,np.rint(q-[x,y]).astype(np.int32),255)
            raw[segment==0]=114
            image_write(frame_file(out,i,"raw",tile),raw)
            if i<1200:
                G=cv.cvtColor(cv.resize(corrected,(480,270),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                R=cv.cvtColor(small[idx],cv.COLOR_BGR2GRAY)
                quality[tile].append({"frame":i,"rectified_native_to_R77_gray_MAE":float(cv.absdiff(G,R).mean()),
                    "grayscale_laplacian_variance_native_area_downsampled":float(cv.Laplacian(G,cv.CV_32F).var()),
                    "grayscale_laplacian_variance_R77":float(cv.Laplacian(R,cv.CV_32F).var()),
                    "near_white_fraction":float((G>=240).mean()),"low_luminance_fraction":float((G<=32).mean())})
        if i and i%200==0:
            elapsed=perf_counter()-run_start
            print(f"Extraction {i}/2461 | stage {elapsed:.1f}s | ETA {elapsed*(2461-i)/i:.0f}s",flush=True)
    if i!=2460:
        raise RuntimeError(f"Unexpected source length: {i+1}")
    save(out/"manifest.json",{"source_sha256":sha,"probe":streams,"views":{
        t:{"geometry":geometry_by_tile[t][2],"quality":quality[t]} for t in VIEWS},
        "frame_ticks":sorted(display),"temporal_support":4,"interval_s":.5,"elapsed_seconds":perf_counter()-run_start})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("video","monitor","output"):
        parser.add_argument(key,type=Path)
    preprocess_main(parser.parse_args())
