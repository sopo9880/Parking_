"""Support short same-camera fragment continuation without merging local tracks."""
from collections import defaultdict

import numpy as np

from vision import body_motion


def recover(boxes, series, publish, closes, camera, images):
    starts = defaultdict(list)
    for key, steps in boxes.items():
        starts[camera(key)].append((min(steps),key))
    by_time = defaultdict(dict)
    for old, path in boxes.items():
        end = max(path)
        candidates = [r for t,r in series[old].items() if end-1<=t<=end and r[-1]<=.5 and r[1]>=.18]
        if old not in closes or not candidates:
            continue
        prior = np.mean([row[0] for row in candidates],axis=0)
        for begin,new in starts[camera(old)]:
            if not .5<=begin-end<=1.5:
                continue
            available = max(publish[new],closes[old],begin)
            if available-begin>2:
                continue
            source,target=path[end],boxes[new][begin]
            before,after,blockers=images(camera(old),end,begin,source["box"])
            fitted,_=body_motion(before,after,source["box"],target["box"],blockers)
            if fitted is None:
                continue
            motion=fitted[0]/source["width"]/(begin-end)
            if np.linalg.norm(motion)<.12 or motion@prior<=0:
                continue
            ratio=np.linalg.norm(motion)/max(.001,np.linalg.norm(prior))
            if .45<=ratio<=2.2:
                by_time[available][old,new]=(begin,begin-end)
    # Keep links as local evidence. Competition in the current availability batch abstains.
    out = []
    seen = set()
    for t,pairs in sorted(by_time.items()):
        for (a,b),(begin,gap) in sorted(pairs.items()):
            if (a in seen or b in seen or sum(a in k or b in k for k in pairs)>1):
                continue
            seen.update((a,b))
            out.append({"old":a,"new":b,"observed_s":begin,"available_s":t,"gap_s":gap})
    return out
