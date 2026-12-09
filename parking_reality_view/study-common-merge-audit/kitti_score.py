"""Evaluate new public video against official identity labels on a fixed split."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from audit import HERE, old, read, save, iou, center
from corrected import Corrected
from kitti_input import digest,SIZE


def ground(path):
    answer={}
    with ZipFile(path) as zipped:
        for name in zipped.namelist():
            if not name.endswith(".txt"):
                continue
            seq=Path(name).stem
            sequence=defaultdict(dict)
            for line in zipped.read(name).decode().splitlines():
                v=line.split()
                at,ident=int(v[0]),int(v[1])
                if ident<0 or v[2] not in ("Car","Van","Truck","Tram"):
                    continue
                sequence[at][ident]=(np.array(v[6:10],float),int(v[4])<2 and float(v[3])<=.5,v[2])
            answer[seq]=sequence
    return answer


def associated(truth,boxes):
    if not truth or not len(boxes):
        return {}
    keys=list(truth)
    cost=np.array([[iou(truth[k][0],row[:4]) for row in boxes] for k in keys])
    return {keys[i]:j for i,j in zip(*linear_sum_assignment(-cost)) if cost[i,j]>=.5}


def read_sequences(images,frame_labels,cached):
    sequences=defaultdict(list)
    for name,dets in cached:
        seq,at=Path(name).stem.split("-")
        frame=int(at)
        raw=cv.imread(str(images/name),cv.IMREAD_GRAYSCALE)
        if raw is None:
            raise OSError(name)
        h,w=raw.shape
        scaled=[SIZE[0]/w,SIZE[1]/h]*2
        known={ident:(box*np.array(scaled),good,cls)
               for ident,(box,good,cls) in frame_labels[seq].get(frame,{}).items()}
        ordered=np.array(dets,dtype=float).reshape(-1,6)
        sequences[seq].append((frame/10,cv.resize(raw,SIZE),ordered,known,associated(known,ordered)))
    return sequences


def select(frames):
    chosen={}
    for i in range(1,len(frames)-3):
        _,_,rows,truth,lookup=frames[i]
        prev_truth,prev_map=frames[i-1][-2:]
        for ident,(box,visible,cls) in truth.items():
            if (cls!="Car" or not visible or ident in chosen or ident not in lookup or
                ident not in prev_map or not prev_truth[ident][1]):
                continue
            shifted=np.linalg.norm(center(box)-center(prev_truth[ident][0]))
            if shifted>=max(5.,.10*(box[2]-box[0])) and box[3]-box[1]>=20:
                chosen[ident]=(i,rows[lookup[ident],:4])
    return chosen


def trial(engine,frames,ident,start,seed):
    for i,(t,image,dets,_,_) in enumerate(frames):
        engine.update(t,image,dets,[("subject",seed)] if i==start else [])
    positions={t:box for t,box,_ in engine.tracks["subject"].log}
    stats=Counter()
    samples=[]
    for t,_,_,truth,matching in frames[start+1:]:
        record=truth.get(ident)
        visible=bool(record and record[1])
        still_labelled=record is not None
        if visible:
            stats["visible"]+=1
        candidate=positions.get(t)
        correct=False
        if candidate is None:
            if visible:
                stats["unknown_visible"]+=1
        else:
            box=np.asarray(candidate)
            correct_overlap=iou(record[0],box) if still_labelled else 0.
            other=max([iou(b,box) for k,(b,ok,_) in truth.items() if ok and k!=ident],default=0.)
            if other>=.5 and other>correct_overlap+.10:
                stats["wrong_observations"]+=1
            elif visible and correct_overlap>=.5 and correct_overlap-other>=.10:
                correct=True
                stats["correct_visible"]+=1
            elif visible:
                stats["unresolved_visible"]+=1
        samples.append((t,visible and ident in matching,correct))
    durations=[]
    chances=0
    i=0
    while i<len(samples):
        if samples[i][1]:
            i+=1
            continue
        while i<len(samples) and not samples[i][1]:
            i+=1
        if i>=len(samples):
            break
        j=i
        while j<len(samples) and samples[j][1]:
            j+=1
        if j-i>=2:
            chances+=1
            matches=[row[0] for row in samples[i:j] if row[2]]
            if len(matches)>=2:
                durations.append(round(matches[0]-samples[i][0],4))
        i=j
    return {**dict(stats),"wrong_target":bool(stats["wrong_observations"]),
            "recovery_chances":chances,"recoveries":len(durations),"delays_s":durations}


def score(images,labels,cache,out):
    config=read(cache)
    if digest(labels)!=config["label_sha256"] or digest(images/"seal.json")!=config["image_seal_sha256"]:
        raise ValueError("The evaluation inputs differ from the detector manifest")
    expected=read(images/"seal.json")["images"]
    if any(digest(images/name)!=fingerprint for name,fingerprint in expected.items()):
        raise ValueError("Public frames changed after detector input sealing")
    if set(expected)!={name for name,_ in config["rows"]}:
        raise ValueError("Incomplete detector output")
    cv.setNumThreads(2)
    sequences=read_sequences(images,ground(labels),config["rows"])
    by_mode=defaultdict(list)
    sequence_counts={}
    for seq,frames in sequences.items():
        candidates=select(frames)
        sequence_counts[seq]={"frames":len(frames),"episodes":len(candidates)}
        for mode in ("I_stationary","J_corrected"):
            for ident,(index,seed) in candidates.items():
                engine=Corrected(5) if mode=="J_corrected" else old.engines(5)[mode]
                by_mode[mode].append(trial(engine,frames,ident,index,seed))
    result={}
    for mode,entries in by_mode.items():
        total=Counter()
        for entry in entries:
            total.update({k:v for k,v in entry.items() if k!="delays_s"})
        delays=[d for entry in entries for d in entry["delays_s"]]
        result[mode]={**dict(total),"subjects":len(entries),"median_reacquisition_s":median(delays) if delays else None,
                      "wrong_target_rate":total["wrong_target"]/max(1,len(entries)),
                      "recovery_rate":total["recoveries"]/max(1,total["recovery_chances"]),
                      "normal_correct_fraction":total["correct_visible"]/max(1,total["visible"]),
                      "unknown_fraction":total["unknown_visible"]/max(1,total["visible"])}
    base,changed=(Counter(result[k]) for k in ("I_stationary","J_corrected"))
    gate={"public_fewer_wrong_targets":changed["wrong_target"]<base["wrong_target"],
          "public_natural_gap_recovery_retained":changed["recoveries"]>=base["recoveries"],
          "public_detectable_challenge_available":base["recovery_chances"]>0,
          "public_normal_observation_retention":changed["correct_visible"]>=.95*base["correct_visible"]}
    save(out,{"sequences":sequence_counts,"scores":result,"gate":gate,"enough_to_extend":all(gate.values()),
              "input_sha256":digest(cache),"labels_sha256":config["label_sha256"],
              "image_provenance":config["archive_etag"],"detector_seconds":config["seconds"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("images","labels","cache","out"):
        parser.add_argument(k,type=Path)
    score(**vars(parser.parse_args()))
