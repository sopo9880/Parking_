"""Post-evaluation only: compare aggregate shifts with pre-existing video event proxies."""
import argparse
from collections import Counter
import json
from pathlib import Path

from field import CAMS, read_records, save


GROUPS={"FIRST_SEEN":"appearance","FOV_ENTRY_CANDIDATE":"appearance",
        "VISIBLE_VACANCY":"visibility_change","FOV_EXIT_CANDIDATE":"screen_exit",
        "PARK_START_CANDIDATE":"parking_start","PARK_COMPLETE_CANDIDATE":"parking_stable",
        "PARK_POSITION_LEFT":"start_leaving_position","MOTION_STARTED":"move_start",
        "OCCLUSION_CANDIDATE":"occlusion","REAPPEARED":"reappearance"}


def run(a):
    m=json.loads(a.metrics.read_bytes())
    frames=list(read_records(a.root/"field"/"timeline.jsonl"))
    capsule={}
    for i,cam in enumerate(CAMS):
        hist=Counter()
        changed=Counter()
        for q in json.loads((a.r86/"event-replay"/f"{cam}-journal.json").read_bytes())["events"]:
            kind=GROUPS.get(q["event"])
            if kind is None:
                continue
            tick=q["tick"]
            hist[kind]+=1
            if any(frames[k]["raw"][i]!=frames[k-1]["raw"][i] for k in range(max(1,tick-2),min(len(frames),tick+3))):
                changed[kind]+=1
        capsule[cam]={k:{"prior_event_proxy_rows":v,"raw_count_changed_within_one_second":changed[k]} for k,v in hist.items()}
    m["video_event_proxy_post_audit"]={"camera":capsule,"validity":"Old R86 model-generated candidate labels, not verified identities or parking events and never loaded during relative inference. No ID, box, or appearance is exported.",
        "cross_camera_transfer_and_simultaneous_duplicate_truth":None,"glare_ground_truth":None,"separate_sensor_refresh_hz":None}
    save(a.metrics,m)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r86","metrics"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
