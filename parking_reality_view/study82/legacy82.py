"""Run frozen R76 under its supported-slot semantics on an already-used source."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def probe(video):
    # This exact MOV has one unique video packet per decoded HEVC picture.
    payload=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_streams","-show_packets","-show_entries","stream=width,height,avg_frame_rate,nb_frames:packet=pts_time",
        "-of","json",str(video)],encoding="utf-8"))
    stream=payload["streams"][0]
    pts=sorted(float(item["pts_time"]) for item in payload["packets"])
    if len(set(pts))!=len(pts) or len(pts)!=int(stream["nb_frames"]):
        raise ValueError("Packet PTS and declared video picture counts differ")
    for window in ("%+3","650%+3","1020%+3"):
        checked=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
            "-read_intervals",window,"-show_frames","-show_entries","frame=best_effort_timestamp_time",
            "-of","json",str(video)],encoding="utf-8"))
        decoded=[float(f["best_effort_timestamp_time"]) for f in checked["frames"]]
        if not decoded or set(decoded)-set(pts):
            raise ValueError("Decoded-frame PTS cross-check failed")
    return pts,[stream["width"],stream["height"]],stream["avg_frame_rate"]


def main(a):
    os.environ["YOLO_OFFLINE"]="true"
    os.chdir(a.repo)
    sys.path.insert(0,str(a.repo))
    from field_validation import read
    from field_package import write
    import r76_field
    frozen=read(a.freeze)
    sources=frozen["historical_inputs"]
    video=Path(sources["video"]["file"])
    rois=read(sources["config"]["file"])["rois"]
    roles=read(sources["legacy_role_registry"]["file"])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    layout=a.output.with_name(a.output.name+"-layout-exact.json" if a.historical_exact_rois else a.output.name+"-layout.json")
    write(layout,{"dataset_id":"R82_HISTORICAL_R76_PARITY","rois":rois,
                  "slots":{x["local_id"]:{"point":x["point"]} for x in roles}})
    r76_field.probe_video=probe
    if a.historical_exact_rois:
        original_validator=r76_field.validate_panels
        import cv2
        import numpy as np
        from field_launch import validate_layout
        def historical_panels(chosen,original,size):
            if chosen!=original:
                return original_validator(chosen,original,size)
            validate_layout(chosen,original,size)
            polygons=[np.float32(roi["points"]) for roi in chosen.values()]
            areas=[float(cv2.intersectConvexConvex(x,y)[0]) for i,x in enumerate(polygons) for y in polygons[i+1:]]
            write(a.output.with_name(a.output.name+"-roi-parity.json"),{"experiment":"TEST_ONLY historical exact ROI",
                  "shared_panel_pixels_by_pair":areas,"policy":"The newer on-site intake guard rejects historical overlap."})
        r76_field.validate_panels=historical_panels
    print("R76 checking immutable inputs and historical registered layout",flush=True)
    r76_field.prepare(video,layout,a.freeze,a.output,test_only=True)
    print("R76 prepared. Running native frozen evaluation offline.",flush=True)
    r76_field.infer(a.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","freeze","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--historical-exact-rois",action="store_true")
    main(p.parse_args())
