"""Pin unchanged detector/lifecycle outputs and publish aggregate-only experiment metrics."""
import argparse
import importlib.metadata
from pathlib import Path
from collections import Counter

import cv2 as cv

from frames82 import VIEWS, save
from observe83 import load, stream


def parity(root,r82,r84):
    rows=list(stream(root/"association-audited"/"timeline.jsonl"))
    result={}
    for cam,tile in enumerate(VIEWS):
        baseline=list(stream(r82/"full-v8m"/f"{tile}.jsonl"))
        r84_rows=load(r84/"replay"/tile/"count-stream.json")
        mismatches=Counter()
        for line in rows:
            t=line["frame"]
            r84_row=r84_rows[str(t)]
            direct=line["local_direct"][cam]
            combined=[line["local_confirmed"][cam],line["local_estimated"][cam]]
            old=baseline[t]
            if t!=old["frame"]:
                raise ValueError("R82 baseline clock differs")
            mismatches["r82_direct"]+=direct!=len(old["direct"])
            mismatches["r84_E_direct"]+=direct!=r84_row["direct"]
            mismatches["r84_E_lifecycle"]+=combined!=r84_row["methods"]["E_map_display_only"]
            mismatches["r82_lifecycle"]+=combined!=[len(old["F"][k]) for k in ("observed","estimated")]
        if any(mismatches.values()):
            raise ValueError(f"Frozen local paths regressed: {tile}: {mismatches}")
        result[tile]={"matched_panel_frames":len(rows),"mismatches":mismatches}
    return result


def assemble(a):
    root=a.root
    browser=load(root/"browser.json")
    public=browser["public"]
    preview=public["redraw"]
    local=browser["local"]
    clip=a.public/"multi-camera-research-demo.mp4"
    cap=cv.VideoCapture(str(clip))
    media={"width":int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),"height":int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)),
        "fps":cap.get(cv.CAP_PROP_FPS),"frames":int(cap.get(cv.CAP_PROP_FRAME_COUNT))}
    cap.release()
    if not all(media.values()):
        raise OSError("No readable public video")
    original=load(root/"regression"/"synthetic.json")
    tests=original["appearance_enabled"]
    visible={k:{"baseline":r["scores"]["A"]["ghost_duration_s"],"visibility":r["scores"]["D"]["ghost_duration_s"]}
             for k,r in tests.items() if r["D_clearances"]}
    result={"field":load(root/"field-evaluation.json"),"field_model_run":load(root/"appearance"/"metrics.json"),
       "association":load(root/"association-audited"/"metrics.json"),"capture_sync":load(root/"clock.json"),
       "detector_batch_precision":load(root/"batch.json"),
       "software_versions":{k:importlib.metadata.version(k) for k in ("ultralytics","torch","torchvision","onnxruntime","numpy","scipy")},
       "detector_count_lifecycle_parity":parity(root,a.r82,a.r84),
       "mesh_provenance":load(root/"published-mesh-audit.json"),
       "public_kitti_stereo":load(root/"public-evaluation.json"),
       "local_regressions":{"R81_cases":original["cases"],"R81_audited_differences":len(original["prior_audited_score_differences"]),
           "R84_appearance_visibility_cases":len(tests),"visibility_clearance_case_ghost_seconds":visible},
       "viewer":{"checked_cameras":public["camera_count"],"public_contains_video_elements":public["video_count"],
           "local_video_elements":local["video_count"],"local_demo_at_shared_monitor_clock_s":local["native_video_positions"],
           "top_and_free_view_verified":public["top_view_changes_projection"],"public_media":media,
           "render_fps_redraw_only":preview["frames"]*1000/preview["elapsed_ms"],"mean_draw_ms":preview["mean_draw_ms"]},
       "confirmed_field_operational_cross_camera_links":0,"field_global_count_validation":None,
       "field_detected_identity_link_failure_cases":"No accepted association; diagnostic candidates remained unadjudicated.",
       "generalization_to_new_parking_site":None}
    save(a.public/"metrics.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","r82","r84","public"):
        p.add_argument(name,type=Path)
    assemble(p.parse_args())
