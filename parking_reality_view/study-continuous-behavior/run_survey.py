"""Single 2 FPS replay of anonymous moving tracks. Detailed evidence stays local."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

from behavior import Action, actions, Hypotheses, match, mutual, pair_support
from fragment import recover
from vision import body_motion, center

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"study-causal-link-stage2"))
from geometry import Coordinates
from compare import speed_baseline

CAMERAS = ("top_left", "bottom_left", "bottom_right")
MODES = ("B_flow", "C_behavior", "D_relative", "E_hypotheses")


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def camera(key):
    return key.split(":",1)[0]


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream,"sha256").hexdigest()


def capture(root, prepared, clock):
    cache = root/"aisle"
    if digest(cache/"detections.jsonl") != prepared["metrics"]["cache_id"]:
        raise ValueError("Detection cache differs from frozen export")
    gray = np.load(cache/"gray.npy", mmap_mode="r")
    geom = Coordinates((864,486),gray.shape[-2:][::-1])
    rows = {tick/10:(i,dets) for i,(tick,dets) in enumerate(
        json.loads(line) for line in (cache/"detections.jsonl").read_text(encoding="utf-8").splitlines())}
    if len(rows) != len(gray):
        raise ValueError("Detection and image cache lengths differ")
    statistics = Counter()
    panels = set()
    boxes, series = {}, {}
    for key,path in prepared["paths"].items():
        c = CAMERAS.index(camera(key))
        boxes[key], series[key] = {}, {}
        for t,det in path:
            box = geom.boxes(det[:4])
            boxes[key][t] = {"box":box,"center":center(box),"width":max(4.,float(box[2]-box[0])),
                             "area":max(1.,float(np.prod(box[2:]-box[:2])))}
        for first, now in zip(list(boxes[key]),list(boxes[key])[1:]):
            gap = now-first
            if not 0 < gap <= 1.5:
                statistics["unobserved_long_gap"] += 1
                series[key][now] = (np.zeros(2),0.,0.,0.,gap)
                continue
            a,b = boxes[key][first],boxes[key][now]
            i,dets = rows[first]
            j,_ = rows[now]
            candidates = [geom.boxes(det[:4]) for det in dets[c]]
            blockers = [other for other in candidates if np.linalg.norm(other-a["box"])>1]
            panels.update(((i,c),(j,c)))
            result,reason = body_motion(gray[i,c], gray[j,c], a["box"], b["box"], blockers)
            statistics[reason] += 1
            if result is None:
                if gap > .5:
                    statistics["gap_without_flow"] += 1
                # An unsupported box jump never becomes a motion signature.
                continue
            delta,scale,angle = result
            v = delta/(a["width"]*gap)
            series[key][now] = (v,float(np.linalg.norm(v)),angle,float(np.log(scale)),gap)
            if gap>.5:
                statistics["short_gap_with_flow"] += 1
    def images(cam, start, end, box):
        index = CAMERAS.index(cam)
        i,dets = rows[start]
        j,_ = rows[end]
        panels.update(((i,index),(j,index)))
        blockers = [geom.boxes(det[:4]) for det in dets[index]]
        return gray[i,index],gray[j,index],[b for b in blockers if np.linalg.norm(b-box)>1]

    publish={key:row["published_s"] for key,row in clock["lifetimes"].items()}
    lost={key:t for key,t in clock["closures"].items()
          if clock["lifetimes"][key]["closing"]["reason"]=="LOST"}
    fragments=recover(boxes,series,publish,lost,camera,images)
    return boxes,series,dict(statistics),len(panels),fragments


def relative_histories(boxes, series):
    peers = defaultdict(dict)
    for a,b in combinations(sorted(boxes),2):
        if camera(a)!=camera(b) or len(set(boxes[a]) & set(boxes[b]))<3:
            continue
        for host,other in ((a,b),(b,a)):
            # A step and its predecessor are observable when the event is emitted.
            cues = pair_support(boxes[host],boxes[other],series[host],float("inf"),0.)
            if cues:
                peers[host][other]=cues
    return peers


def windowed(history, now, width):
    return [a for a in history if now-width <= a.t <= now]


def overlap_status(candidates, settings):
    return mutual({k:v["score"] for k,v in candidates.items()},settings["competitor_margin"])


def examine(audit, boxes, series, fragments, settings):
    publish = {k:row["published_s"] for k,row in audit["lifetimes"].items()}
    if set(boxes)-publish.keys():
        raise ValueError("Missing publication timestamp")
    closes = audit["closures"]
    keys = sorted(boxes)
    histories = {k:actions(series[k]) for k in keys}
    for witness in fragments:
        histories[witness["new"]].append(Action(witness["available_s"],"RETURN",witness["gap_s"]))
    for sequence in histories.values():
        sequence.sort(key=lambda x:x.t)
    peer = relative_histories(boxes,series)
    start = {k:min(boxes[k]) for k in keys}
    end = {k:max(boxes[k]) for k in keys}
    time_max = 1230.
    scores = {k:{} for k in MODES[:3]}
    causal = {k:{} for k in MODES[:3]}
    conflicts = {k:set() for k in MODES[1:]}
    tested_overlap, tested_handoff, handoff = set(),set(),{}
    mht = Hypotheses(settings)
    offline_pairs = defaultdict(dict)
    for n in range(2461):
        t = n/2
        live = [k for k in keys if publish[k]<=t and
                ((closes[k]>=t if k in closes else True) and
                 any(at in boxes[k] for at in (t,t-.5,t-1)))]
        recent = [k for k in keys if k in closes and publish[k]<=t and
                  closes[k]<=t<=closes[k]+settings["handoff_window_s"] and
                  audit["lifetimes"][k]["closing"]["reason"]=="LOST"]
        options = {k:{} for k in MODES[:3]}
        signatures = {k:windowed(histories[k],t,settings["overlap_history_s"]) for k in live}
        relative = {k:{other:windowed(events,t,settings["overlap_history_s"])
                       for other,events in peer[k].items() if publish[other]<=t} for k in live}
        for a,b in combinations(live,2):
            if camera(a)==camera(b) or not (t in boxes[a] or t in boxes[b]):
                continue
            # Matching uses time and within-camera transitions. No cross-view coordinates.
            pair = (a,b)
            tested_overlap.add(pair)
            speed = [{s:(r[0],r[1]) for s,r in series[k].items()
                      if t-13<=s<=t and r[-1]<=.5} for k in pair]
            if speed_baseline(*speed):
                options["B_flow"][pair] = {"score":1.,"last_support":t}
            evidence = match(signatures[a],signatures[b],relative[a],relative[b],settings)
            if evidence:
                options["C_behavior"][pair] = evidence
                if evidence["peers"]>=settings["relative_minimum_events"]:
                    options["D_relative"][pair] = {**evidence,"score":evidence["score"]+.1*evidence["peers"]}
        for a in recent:
            for b in live:
                if (camera(a)==camera(b) or not 0<=start[b]-end[a]<=settings["handoff_window_s"]
                        or t>start[b]+7):
                    continue
                pair = a,b
                tested_handoff.add(pair)
                before = [x for x in histories[a] if end[a]-5<=x.t<=end[a] and x.t<=t]
                after = [x for x in histories[b] if start[b]<=x.t<=min(t,start[b]+5)]
                if len({x.kind for x in before})>=2 and len({x.kind for x in after})>=2:
                    handoff.setdefault(pair,{"first_candidate_s":t,"last_actions":[x.kind for x in before],
                        "first_actions":[x.kind for x in after],"state":"HANDOFF_PENDING"})
        for mode, candidates in options.items():
            winners, contested = overlap_status(candidates, settings)
            if mode in conflicts:
                conflicts[mode].update(contested)
            for pair in winners:
                causal[mode].setdefault(pair,t)
            for pair,row in candidates.items():
                previous=scores[mode].get(pair)
                if previous is None or previous["score"] < row["score"]:
                    scores[mode][pair]=row
                if mode=="D_relative":
                    offline_pairs[pair][t]=row
        conflicts["E_hypotheses"].update(mht.step(t,options["D_relative"]))
    mht.step(time_max+.5,{})
    offline = {mode:overlap_status(rows,settings)[0] for mode,rows in scores.items()}
    # Retrospective E can inspect all updates for a pair before resolving choices.
    eligible = {}
    for pair, timeline in offline_pairs.items():
        first=min(timeline)
        old=timeline[first]["last_support"]
        more = [row for t,row in timeline.items() if t-first>=settings["confirmation_delay_s"]
                and row["last_support"]>old]
        if more:
            eligible[pair]=max(more,key=lambda r:r["score"])
    offline["E_hypotheses"], _ = overlap_status(eligible,settings)
    causal["E_hypotheses"] = mht.accepted
    for pair, row in handoff.items():
        row["state"]="UNRESOLVED_LOST"
        row["overlapping_alternatives"]=sum(other!=pair and bool(set(pair)&set(other)) for other in handoff)
    details = {
        "overlap":{mode:[{"pair":pair,**row} for pair,row in values.items()] for mode,values in scores.items()},
        "offline":{mode:sorted(pairs) for mode,pairs in offline.items()},
        "causal":{mode:[{"pair":pair,"available_s":t} for pair,t in values.items()] for mode,values in causal.items()},
        "handoff_tested":sorted(tested_handoff),
        "handoff":[{"pair":pair,**row} for pair,row in handoff.items()],
        "local_loss":[{"track":k,"t":t,"state":"LOCAL_LOST"} for k,t in sorted(closes.items())
                      if audit["lifetimes"][k]["closing"]["reason"]=="LOST"],
        "hypothesis_events":mht.log
    }
    counts = {mode:{"evidence_pairs":len(scores.get(mode,scores["D_relative"])),
                    "competing_pairs":len(conflicts.get(mode,())),
                    "causal_candidates":len(causal[mode]),"retrospective_candidates":len(offline[mode]),
                    "unresolved_overlap_fraction":1-len(causal[mode])/max(1,len(tested_overlap))}
              for mode in MODES}
    return details,counts,{"overlap_pairs":len(tested_overlap),"handoff_pairs":len(tested_handoff),
                           "handoff_pending_pairs":len(handoff),"verified_handoffs":0,
                           "local_lost":len(details["local_loss"])}


def regression(root, details, boxes, audit):
    """Read reference files only after recording the inference seal."""
    camera_ref = {"M02":("top_left","bottom_left"),"M03":("top_left","bottom_left"),
                  "M04":("bottom_left","top_left"),"M10":("bottom_right","bottom_left"),
                  "M15":("bottom_right","bottom_left")}
    references = [r for r in read(root/"simultaneous-review"/"work-three-view-sealed.json")["records"]
                  if r["continuity"]=="extension"]
    if len(references)!=5:
        raise ValueError("Expected five development windows")

    def contains(pair, reference):
        one,two=camera_ref[reference["id"]]
        keys={camera(k):k for k in pair}
        if set(keys)!={one,two}:
            return False
        a,b=boxes[keys[one]],boxes[keys[two]]
        first,last=reference["witness"]
        return min(a)<=first and max(a)>=reference["first_s"] and min(b)<=last and max(b)>=first

    tested = set(map(tuple,details["handoff_tested"]))
    pending = {tuple(row["pair"]) for row in details["handoff"]}
    prior = {(r["from"],r["to"]) for r in audit["sequential"]}
    return {"work_windows":len(references),"work_windows_with_candidate":{
                k:sum(any(contains(pair,r) for pair in pairs) for r in references)
                for k,pairs in details["offline"].items()},
            "old_handoff_pairs":len(prior),"old_handoff_reconsidered":len(prior & tested),
            "old_handoff_pending":len(prior & pending)}


def replay(root, out):
    started=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    store=root/"causal-link-stage2-package"
    prepared_path=store/"features-local.json"
    prepared=read(prepared_path)
    audit_path=root/"causal-link-audit-coordinates"/"diagnostics-local.json"
    if digest(audit_path)!=prepared["metrics"]["audit_id"]:
        raise ValueError("Published track clocks differ from frozen export")
    audit=read(audit_path)
    # Do not provide the frozen 50-pair list or Work records to the matcher.
    clock={k:audit[k] for k in ("lifetimes","closures")}
    settings=read(HERE/"protocol.json")
    cv.setNumThreads(2)
    boxes,series,flow_stats,panels,fragments=capture(root,prepared,clock)
    details, methods, pairs=examine(clock,boxes,series,fragments,settings)
    details["local_fragment_witnesses"]=fragments
    seal_path=out/"evidence-local.json"
    save(seal_path,details)
    seal=digest(seal_path)
    old=read(store/"comparisons-local.json")
    combined=sum(row["combined_candidate"] for row in old["comparisons"]["overlap"])
    methods={"A_frozen":{"evidence_pairs":combined,"causal_candidates":None,
             "retrospective_candidates":len(old["mutual"]),"competing_pairs":None},**methods}
    summary={"methods":methods,"pair_scope":pairs,"regression":regression(root,details,boxes,audit),
             "local_motion":{"tracks":len(boxes),"gray_panel_frames_read":panels,"flow_status":flow_stats,"fragment_witnesses":len(fragments)},
             "field_identity_precision_recall":None,"field_false_merge_rate":None,
             "seconds":round(perf_counter()-started,3),"opencv":cv.__version__,
             "cache_sha256":prepared["metrics"]["cache_id"],"frozen_tracks_sha256":digest(prepared_path),
             "protocol_sha256":digest(HERE/"protocol.json"),"evidence_seal":seal}
    save(out/"field-summary.json",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    replay(**vars(cli.parse_args()))
