
"""Compare appearance and movement for frozen candidates. Never changes a counter."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DISTANCE=.28
MARGIN=.08
SYNC=.87
LAGS=(-1.,-.5,0.,.5,1.)


def read(p):
    return json.loads(p.read_bytes())


def anchor(box):
    return np.array([(box[0]+box[2])/2,box[3]])


def steps(path):
    answer={}
    for (a,one),(b,two) in zip(path,path[1:]):
        if not .19<=b-a<=1.01:
            continue
        width=max(14,one[2]-one[0],two[2]-two[0])
        vec=(anchor(two)-anchor(one))/(width*(b-a))
        answer[b]=(vec,np.linalg.norm(vec))
    return answer


def speed_baseline(a,b):
    for end in sorted(set(a)|set(b)):
        if not a.keys() or not b.keys():
            return False
        if min(abs(end-max(a)),abs(end-max(b)))>13 and end>min(max(a),max(b))+13:
            continue
        for lag in LAGS:
            shared=[(v[1],b[t+lag][1]) for t,v in a.items()
                    if end-13<=t<=end and end-13<=t+lag<=end and t+lag in b]
            if len(shared)<8:
                continue
            x,y=np.asarray(shared).T
            if min(x.std(),y.std())>=.08 and ((x>.20)&(y>.20)).sum()>=4:
                if np.corrcoef(x,y)[0,1]>=SYNC:
                    return True
    return False


def behavior(series):
    tokens=[]
    items=sorted(series.items())
    for i, (t,(vec,speed)) in enumerate(items):
        if not 2<=i<len(items)-1:
            continue
        before=items[i-2:i]
        after=items[i:i+2]
        if t-before[0][0]>1.5 or after[-1][0]-t>.75:
            continue
        prior,now=[float(np.mean([v[1] for _,v in segment])) for segment in (before,after)]
        token=None
        if all(v[1]<=.12 for _,v in after) and prior>.28:
            token="STOP"
        elif all(v[1]<=.12 for _,v in before) and now>.28:
            token="RESUME"
        elif min(prior,now)>.20:
            a,b=[np.mean([v[0] for _,v in segment],axis=0) for segment in (before,after)]
            norm=np.linalg.norm(a)*np.linalg.norm(b)
            if norm>1e-5 and (a@b)/norm<.45:
                token="TURN"
        if token and (not tokens or tokens[-1][1]!=token or t-tokens[-1][0]>1.25):
            tokens.append((t,token))
    return tokens


def behavior_matches(a,b):
    """Match ordered events with a single feasible display lag, never signed angles."""
    options=[]
    for lag in LAGS:
        matches=[]
        index=0
        for t,label in a:
            for j in range(index,len(b)):
                y,other=b[j]
                if y>t+lag+1:
                    break
                if other==label and abs(y-t-lag)<=1:
                    matches.append(label)
                    index=j+1
                    break
        options.append(matches)
    return max(options,key=lambda x:(len(set(x)),len(x)))


def signature(items,method):
    available=[item["features"][method] for item in items
               if item["quality"]=="usable" and item["features"] is not None]
    if len(available)<2:
        return None
    array=np.mean(available,axis=0)
    return array/(array.sum() or 1)


def distance(profiles,a,b,role_a,role_b,method):
    s=signature(profiles.get(a,{}).get(role_a,[]),method)
    t=signature(profiles.get(b,{}).get(role_b,[]),method)
    return None if s is None or t is None else float(np.abs(s-t).sum()/2)


def unambiguous(scored):
    options=defaultdict(list)
    for a,b,score in scored:
        options[a].append((score,b))
        options[b].append((score,a))
    best={}
    for key,possible in options.items():
        possible.sort(reverse=True)
        if len(possible)==1 or possible[0][0]-possible[1][0]>=MARGIN:
            best[key]=possible[0][1]
    return [(a,b) for a,b,_ in scored if best.get(a)==b and best.get(b)==a]


def event_states(sequential,end_s=1230):
    """Log local losses and unresolved handoff windows without count changes."""
    out=[]
    grouped=defaultdict(list)
    for a,b,last,appeared,verified in sequential:
        grouped[a].append((b,last,appeared,verified))
    for a,entries in sorted(grouped.items()):
        last=min(row[1] for row in entries)
        out.append({"track":a,"t":last,"state":"LOCAL_LOST"})
        pending=[row for row in entries if row[2]<=last+8]
        if pending:
            out.append({"track":a,"t":min(row[2] for row in pending),"state":"HANDOFF_PENDING"})
        verified=[row for row in pending if row[3]]
        if len(verified)==1 and len(pending)==1:
            out.append({"track":a,"t":verified[0][2],"to":verified[0][0],"state":"CROSS_CAMERA"})
        elif last+8<=end_s:
            out.append({"track":a,"t":last+8,"state":"UNRESOLVED_LOST"})
    return sorted(out,key=lambda x:x["t"])


def compare(local,audit,work,output):
    prepared=read(local)
    reviewed=read(audit)
    p,profiles=prepared["paths"],prepared["profiles"]
    speed={key:steps(path) for key,path in p.items()}
    tokens={key:behavior(s) for key,s in speed.items()}
    field_seq={(r["from"],r["to"]):r for r in reviewed["sequential"]}
    methods=("gray","color","shape")
    results={"overlap":[],"sequential":[]}
    for mode,pairs in ((k,prepared[k]) for k in results):
        ra,rb=("whole","whole") if mode=="overlap" else ("end","start")
        for a,b in pairs:
            values={m:distance(profiles,a,b,ra,rb,m) for m in methods}
            reference=field_seq.get((a,b),{})
            motion=behavior_matches(tokens[a],tokens[b]) if mode=="overlap" else []
            speed_ok=speed_baseline(speed[a],speed[b]) if mode=="overlap" else False
            paired_appearance=all(values[m] is not None and values[m]<=DISTANCE for m in ("color","shape"))
            directional=bool(reference.get("outward") and reference.get("inward") and reference.get("aisle_both"))
            agreement=paired_appearance and len(set(motion))>=2 and "TURN" in motion
            results[mode].append({"a":a,"b":b,"distance":values,"speed_pass":speed_ok,"tokens":motion,
                                  "direction_pass":directional,"appearance_both":paired_appearance,
                                  "combined_candidate":bool(agreement if mode=="overlap" else paired_appearance and directional)})
    scored=[(r["a"],r["b"],1-(r["distance"]["color"]+r["distance"]["shape"])/2)
            for r in results["overlap"] if r["combined_candidate"]]
    winners=unambiguous(scored)
    # Sequential routes are inventoried by camera and frozen portal-direction
    # evidence. There is no field-verified camera-to-camera correspondence.
    routes=Counter((r["a"].split(":")[0],r["b"].split(":")[0]) for r in results["sequential"]
                   if r["direction_pass"])
    def span(key):
        return p[key][0][0],p[key][-1][0]
    # Do not turn anonymous endpoint windows into identity labels.
    camera_ref={"M02":("top_left","bottom_left"),"M03":("top_left","bottom_left"),
                "M04":("bottom_left","top_left"),"M10":("bottom_right","bottom_left"),
                "M15":("bottom_right","bottom_left")}
    reference=[]
    for row in read(work)["records"]:
        if row["continuity"]!="extension":
            continue
        if row["id"] not in camera_ref:
            raise ValueError("Changed reference set")
        src,dst=camera_ref[row["id"]]
        matches=[]
        for winner in winners:
            by_cam={k.split(":")[0]:k for k in winner}
            if {src,dst}!=set(by_cam):
                continue
            first,last=row["witness"]
            a,b=span(by_cam[src]),span(by_cam[dst])
            if a[0]<=first and a[1]>=row["first_s"] and b[0]<=last and b[1]>=first:
                matches.append(winner)
        reference.append({"case":row["id"],"winner_in_window":bool(matches)})
    assert len(reference)==5

    sequence_for_state=[]
    for key,life in reviewed["lifetimes"].items():
        if life["closing"]["reason"]!="LOST":
            continue
        loss=reviewed["closures"][key]
        rows=[(r["b"],reviewed["lifetimes"][r["b"]]["published_s"])
              for r in results["sequential"] if r["a"]==key and r["combined_candidate"]]
        sequence_for_state.extend((key,b,loss,max(loss,t),False) for b,t in rows)
        if not rows:
            sequence_for_state.append((key,None,loss,float("inf"),False))
    states=event_states(sequence_for_state)
    data={"preparation":prepared["metrics"],"work_sha256":sha256(work.read_bytes()).hexdigest(),
          "comparisons":{},"mutual_simultaneous_candidates":len(winners),
          "sequential_verified_routes":0,"sequential_verified_links":0,
          "sequential_direction_only_camera_routes":{"→".join(route):n for route,n in sorted(routes.items())},
          "local_loss_state_counts":dict(Counter(x["state"] for x in states)),
          "work_regression_windows":len(reference),
          "work_windows_with_mutual_candidate":sum(r["winner_in_window"] for r in reference),
          "field_identity_accuracy":None}
    for key,rows in results.items():
        data["comparisons"][key]={"pairs":len(rows),
            "appearance":{method:{"usable":sum(r["distance"][method] is not None for r in rows),
                                  "pass":sum(r["distance"][method] is not None and
                                             r["distance"][method]<=DISTANCE for r in rows)}
                          for method in methods},
            "color_and_shape_pass":sum(r["appearance_both"] for r in rows),
            "speed_pass":sum(r["speed_pass"] for r in rows) if key=="overlap" else None,
            "direction_pass":sum(r["direction_pass"] for r in rows) if key=="sequential" else None,
            "behavior_order_pass":sum(len(set(r["tokens"]))>=2 and "TURN" in r["tokens"] for r in rows)
                                 if key=="overlap" else None,
            "combined_candidates":sum(r["combined_candidate"] for r in rows)}
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (local.parent/"comparisons-local.json").write_text(json.dumps({"comparisons":results,"states":states,
                "mutual":winners,"reference":reference},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("local","audit","work","output"):
        cli.add_argument(name,type=Path)
    compare(**vars(cli.parse_args()))
