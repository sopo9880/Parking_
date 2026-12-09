"""Extract source pixels with a PTS upper bound and no detector inputs."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess
import re

import cv2 as cv
import numpy as np

CAMS = ("top_left", "bottom_left", "bottom_right")
TIMES = range(0, 1231, 10)
SIZE = (864, 486)
PANEL_KEYS = ((0, 0), (1, 0), (1, 1))


def read(path):
    data = cv.imread(str(path))
    if data is None:
        raise OSError(path)
    return data


def save(path, data):
    ok, buf = cv.imencode(".png", data)
    if not ok:
        raise OSError(path)
    path.write_bytes(buf)


def projection(grid, src_w, src_h):
    grid = np.asarray(grid) * [src_w / 960, src_h / 540]
    w, h = SIZE
    dest = np.float32([[-.02*w,-.05*h],[1.02*w,-.05*h],[1.02*w,1.02*h],[-.02*w,1.02*h]])
    return [cv.getPerspectiveTransform(
        np.float32([grid[i,j],grid[i,j+1],grid[i+1,j+1],grid[i+1,j]]),dest)
        for i,j in PANEL_KEYS]


def run(video, monitor, output):
    output.mkdir(parents=True, exist_ok=True)
    info = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_packets",
        "-show_streams","-show_entries","packet=pts_time:stream=width,height",
        "-of","json",str(video)])
    info = json.loads(info)
    w, h = info["streams"][0]["width"], info["streams"][0]["height"]
    stamps = sorted(float(f["pts_time"]) for f in info["packets"])
    if not stamps or stamps != sorted(stamps):
        raise ValueError("Cannot establish presentation ordering")
    target = sorted({v for t in TIMES for v in (t,max(t-.5,0),max(t-1.,0))})
    requested = {}
    for t in target:
        i = bisect_right(stamps, t + 1e-8)-1
        if i < 0 or t - stamps[i] > .08:
            raise ValueError(f"Source timing unavailable for {t}")
        requested.setdefault(i,[]).append(t)
    runs=[]
    latest={}
    for index in requested:
        residue=index%300
        previous=latest.get(residue)
        if previous is not None and runs[previous][1]+300==index:
            runs[previous][1]=index
        else:
            latest[residue]=len(runs)
            runs.append([index,index])
    expr="+".join(f"between(n,{first},{last})*eq(mod(n,300),{first%300})" for first,last in runs)
    filter_file = output / "select.txt"
    filter_file.write_text("select='" + expr +
                           "',hwdownload,format=p010le,showinfo,format=bgr24", encoding="ascii")
    command = ["ffmpeg","-nostdin","-v","info","-hwaccel","cuda","-hwaccel_output_format","cuda",
        "-i",str(video),"-vf",filter_file.read_text(encoding="ascii"),"-fps_mode","passthrough",
        "-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
    mat = projection(json.loads(monitor.read_bytes())["monitor_grid"]["grid_xy"],w,h)
    log = output / "decode.log"
    with log.open("wb") as err, subprocess.Popen(command,stdout=subprocess.PIPE,stderr=err) as proc:
        for i in requested:
            raw = proc.stdout.read(w*h*3)
            if len(raw) != w*h*3:
                raise OSError(f"Source frame {i} unavailable")
            frame = np.frombuffer(raw,np.uint8).reshape(h,w,3)
            for camera, matrix in zip(CAMS,mat,strict=True):
                panel = cv.warpPerspective(frame,matrix,SIZE,flags=cv.INTER_LINEAR)
                for t in requested[i]:
                    save(output / f"{camera}-{int(t*2):04d}.png",panel)
        if proc.wait():
            raise OSError("Source extraction failed")
    decoded = re.findall(r"pts_time:([0-9.eE+-]+)",log.read_text(encoding="utf-8",errors="replace"))
    if len(decoded)!=len(requested) or any(abs(float(a)-stamps[i])>.006 for a,i in zip(decoded,requested,strict=True)):
        raise ValueError("Decoded PTS does not equal requested packets")
    (output/"source-timing.json").write_text(json.dumps({"source_size":[w,h],"panel_size":SIZE,
        "max_frame_age_s":max(t-stamps[i] for i,ts in requested.items() for t in ts),
        "source_frames":len(requested),"output_panel_frames":sum(len(ts) for ts in requested.values())*3,
        "requested_to_pts":[[t,stamps[i]] for i,ts in requested.items() for t in ts]},indent=2),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("video","monitor","output"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
