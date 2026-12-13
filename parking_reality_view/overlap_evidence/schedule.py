"""Evaluation-only extraction of frame indices. Pass no patch, answer or camera to the detector."""
from collections import defaultdict
import csv
import os
from pathlib import Path

from anchors import sealed, check_source, SOURCE_SHA
from frozen import sha, save, read, OUT, LOCAL

ARCHIVE=Path(os.environ.get('PARKING_ARCHIVE',
        Path.home()/'OneDrive/Desktop/parking_slot_engine/user_data/autonomous_research'))
REPLAY=LOCAL/'ParkingRealityView82'/'legacy-native-final'
D55=ARCHIVE/'new_local_validation_55_02'/'ALL_35_LOCAL_TIME_GT_EVALUATION.csv'
D75=ARCHIVE/'occlusion_ownership_75_01'/'evaluation'/'EXACT_35_COMPARISON.csv'
OTHERS=[ARCHIVE/d/'VERIFIED_FINAL_ANSWERS.json' for d in ('verified_negative_gt_01','v2_policy_verified_01')]


def read55(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def eligible():
    for row in read55(D55):
        yield int(row['frame']),round(float(row['PTS']),6),row,'direct'
    for path in OTHERS:
        for row in read(path):
            if (row.get('video_sha256')!=SOURCE_SHA or row.get('field')!='occupancy'
                    or row.get('comparison_mode')!='SAME_FRAME'):continue
            frame=row.get('answer_frame',row['current'].get('frame'))
            pts=row.get('answer_PTS',row['current'].get('pts'))
            if frame is None or pts is None:continue
            yield int(frame),round(float(pts),6),row,'other'


def archive():
    # Check the archived source timebase, never consume a configured ROI here.
    clips=read(REPLAY/'field.json')['clips']
    if not clips or not all(c['video_sha']==SOURCE_SHA and
            c['pts_sha']==sha(REPLAY/'pts.json') for c in clips.values()):
        raise ValueError('Source mismatch')
    pts=check_source()
    if read(REPLAY/'pts.json')!=pts.tolist():raise ValueError('Inconsistent PTS array')
    return pts


def run():
    sealed()
    pts=archive()
    keys={(f,t) for f,t,_,_ in eligible()}
    if not all(0<=f<len(pts) and round(float(pts[f]),6)==t for f,t in keys):
        raise ValueError('Original frame and PTS must correspond exactly')
    indices=sorted({f for f,t in keys})
    save(OUT/'times-private.json',indices)
    seal=dict(frames=len(indices),sources=[sha(p) for p in [D55,*OTHERS]],
              indices=sha(OUT/'times-private.json'),parent=read(OUT/'anchors-seal.json')['sealed'])
    save(OUT/'times-seal.json',seal)
    print('requested exact frame count',len(indices))


if __name__=='__main__':run()
