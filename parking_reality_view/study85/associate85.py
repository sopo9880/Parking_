"""Causal cross-panel candidates with disjoint, reversible research identities."""
import argparse
from collections import Counter,defaultdict,deque
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from frames82 import VIEWS,save
from observe83 import load,put,stream
from features85 import RULE,norm

Q=RULE["association"]
AGE=round(2*RULE["features"]["recent_observation_seconds"])
DEVELOP=RULE["timeline"]["development_ticks"][1]
NAMES=("A_sum","B_appearance","C_time","D_history","E_relation","F_conservative")


def global_key(a,b=None):
    parts=sorted([a,b] if b is not None else [a])
    return ("G" if b else "L")+"-"+"-".join(f"{cam+1}.{track}" for cam,track in parts)


def pair(a,b):
    return tuple(sorted((a,b)))


class Links:
    def __init__(self):
        self.active={}
        self.journal=[]

    def add(self,a,b,t,confidence,kind):
        if a[0]==b[0] or a in self.active or b in self.active:
            return False
        key=global_key(a,b)
        self.active[a]=b
        self.active[b]=a
        self.journal.append({"frame":t,"global_id":key,"locals":[a,b],"status":"ASSOCIATED","kind":kind,"score":confidence})
        return True

    def remove(self,a,t,reason):
        b=self.active.pop(a,None)
        if b is not None:
            self.active.pop(b,None)
            self.journal.append({"frame":t,"global_id":global_key(a,b),"locals":[a,b],"status":"UNKNOWN","reason":reason})
        return b


def disjoint(options):
    g=nx.Graph()
    for key,score in sorted(options.items()):
        g.add_edge(*key,weight=float(score))
    return sorted([pair(a,b) for a,b in nx.max_weight_matching(g,maxcardinality=True)],key=str)


def candidates(keys,pool,summary,t,quality):
    result={}
    for a,b in combinations(keys,2):
        if a[0]==b[0] or a not in pool or b not in pool:
            continue
        x,y=pool[a],pool[b]
        if t-x["frame"]>AGE or t-y["frame"]>AGE:
            continue
        local_a,local_b=summary[a],summary[b]
        if local_a["obs"]["class"]!=local_b["obs"]["class"]:
            continue
        # Size and panel-axis heading are diagnostic. Camera geometry is unaligned.
        raw=float(x["osnet"]@y["osnet"])
        general=float(x["resnet"]@y["resnet"])
        hand=float(x["handmade"]@y["handmade"])
        score=.8*raw+.14*general+.06*hand
        same_state=(local_a["obs"]["motion"]==local_b["obs"]["motion"])
        temporal_x=quality[a]
        temporal_y=quality[b]
        result[pair(a,b)]={"appearance":raw,"joint":score,"generic":general,"handmade":hand,"t":t,
                          "latest_both":max(t-x["frame"],t-y["frame"])<=6,
                          "support_samples":min(temporal_x["n"],temporal_y["n"]),
                          "quality_good":temporal_x["good"] and temporal_y["good"],
                          "state_agrees":same_state,"class":local_a["obs"]["class"]}
    return result


def choices(options,gate,margin,field="joint"):
    by_cam=defaultdict(list)
    for (a,b),r in options.items():
        value=r[field]
        by_cam[a[0],b[0]].append((a,b,value))
    chosen={}
    for group in by_cam.values():
        keys_a=sorted({a for a,_,_ in group})
        keys_b=sorted({b for _,b,_ in group})
        idx_a={k:i for i,k in enumerate(keys_a)}
        idx_b={k:i for i,k in enumerate(keys_b)}
        m=np.zeros((len(keys_a),len(keys_b)))
        for a,b,v in group:
            m[idx_a[a],idx_b[b]]=v
        rr,cc=linear_sum_assignment(-m)
        for i,j in zip(rr,cc):
            v=m[i,j]
            if v<gate:
                continue
            others=np.r_[np.delete(m[i],j),np.delete(m[:,j],i)]
            other=float(max(others,default=0))
            if v-other>=margin:
                chosen[pair(keys_a[i],keys_b[j])]=float(v)
    # Also require a margin against third-camera alternatives before the disjoint selection.
    if margin>0:
        filtered={}
        for k,v in chosen.items():
            competitors=[s for candidate,s in chosen.items() if candidate!=k and (candidate[0] in k or candidate[1] in k)]
            if v-max(competitors,default=0)>=margin:
                filtered[k]=v
        chosen=filtered
    return {ab:chosen[ab] for ab in disjoint(chosen)}


def field(a):
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    raw=load(a.features/"appearance-index.json")
    with np.load(a.features/"appearance.npz") as weights:
        vectors={k:weights[k].copy() for k in weights.files}
    pos=defaultdict(dict)
    for i,r in enumerate(raw):
        pos[r["frame"]][(r["camera"],r["id"])]=i
    streams=[iter(stream(a.r83/"observations"/f"{tile}.jsonl")) for tile in VIEWS]
    history={}
    samples=defaultdict(lambda:deque(maxlen=16))
    simultaneous_streak={}
    link=Links()
    handoff=Links()
    finalized=set()
    state_counts=Counter()
    connected=Counter()
    direction_stat=Counter()
    relation_seen=defaultdict(set)
    relation_ready={}
    verified_candidate_frames=[]
    diagnostics=[]
    summaries=[]
    latency=[]
    lower_proposals=[]
    start=perf_counter()
    with (out/"timeline.jsonl").open("w",encoding="utf-8") as writer:
        for t in range(2461):
            ft=perf_counter()
            rows=[next(x) for x in streams]
            if any(r["frame"]!=t for r in rows):
                raise RuntimeError("CCTV decoded sample clocks differ")
            current={}
            for cam,r in enumerate(rows):
                for v in r["C"]["observed"]:
                    key=(cam,v["id"])
                    current[key]=v
                    if key not in history:
                        history[key]={"first":t,"last":t,"obs":v,"start_point":v["contact"],"moving":0}
                    q=history[key]
                    q["last"]=t
                    q["obs"]=v
                    q["moving"]+=v["motion"]=="MOVING"
            from_index=pos.get(t,{})
            for k,i in from_index.items():
                samples[k].append((t,i))
            last_vectors={}
            multi={}
            quality={}
            for key,sequence in list(samples.items()):
                if t-sequence[-1][0]>AGE+150:
                    samples.pop(key)
                    continue
                i=sequence[-1][1]
                last=raw[i]
                good=[j for _,j in sequence if t-raw[j]["frame"]<=AGE and raw[j]["neighbor_overlap_iou"]<.40
                      and raw[j]["reflective_pixels_proxy"]<.23 and not raw[j]["truncated"]]
                use=good[-8:] or [i]
                last_vectors[key]={k:x[i] for k,x in vectors.items()}|{"frame":sequence[-1][0]}
                multi[key]={k:norm(x[use].mean(axis=0)) for k,x in vectors.items()}|{"frame":sequence[-1][0]}
                quality[key]={"n":len(good),"good":len(good)>=3 and last["confidence"]>=.40}
            simultaneous=candidates(sorted(current),last_vectors,history,t,quality)
            repeated=candidates(sorted(current),multi,history,t,quality)
            B=choices(simultaneous,Q["appearance_gate"],0,"appearance")
            C=choices({k:v for k,v in simultaneous.items() if v["latest_both"]},Q["joint_gate"],.02)
            passed={k:v for k,v in repeated.items() if v["latest_both"] and v["support_samples"]>=3}
            D0=choices(passed,Q["track_gate"],Q["min_margin"])
            alive={}
            for k,v in D0.items():
                prev=simultaneous_streak.get(k)
                ticks=prev+1 if prev is not None else 1
                alive[k]=ticks
            simultaneous_streak=alive
            D={k:v for k,v in D0.items() if alive[k]>=Q["simultaneous_persistence_ticks"]}
            for key in list(link.active):
                mate=link.active.get(key)
                if mate is not None and key<mate and (pair(key,mate) not in D or key not in current or mate not in current):
                    link.remove(key,t,"competing, stale or missing simultaneous evidence")
            for (x,y),value in D.items():
                link.add(x,y,t,value,"simultaneous appearance research")
            t_candidates={}
            if t%RULE["features"]["every_ticks"]==0:
                for k in sorted(current):
                    if k not in multi or k in handoff.active or t-history[k]["first"]>24 or k in finalized:
                        continue
                    q=history[k]
                    if q["moving"]<2:
                        continue
                    options=[]
                    for prev,d in history.items():
                        gap=(t-d["last"])/2
                        if (prev[0]==k[0] or prev not in multi or d["moving"]<4 or prev in handoff.active or d["obs"]["class"]!=q["obs"]["class"]
                                or gap<Q["temporal_min_gap_s"] or gap>Q["temporal_max_gap_s"]):
                            continue
                        if d["last"]>=q["first"]:
                            continue
                        score=.80*float(multi[k]["osnet"]@multi[prev]["osnet"])+.15*float(multi[k]["resnet"]@multi[prev]["resnet"])+.05*float(multi[k]["handmade"]@multi[prev]["handmade"])
                        if score>=Q["graph_gate"]:
                            options.append((score,prev,gap))
                    options.sort(reverse=True)
                    if options:
                        val,old,gap=options[0]
                        if len(options)==1 or val-options[1][0]>=Q["min_margin"]:
                            t_candidates[(old,k)]={"score":val,"gap_display_seconds":gap}
                used=set()
                for (old,new),value in sorted(t_candidates.items(),key=lambda kv:-kv[1]["score"]):
                    if old in used or new in used:
                        continue
                    used.update((old,new))
                    if handoff.add(old,new,t,value["score"],"temporal hypothesis; no simultaneous count adjustment"):
                        finalized.update((old,new))
                        direction_stat[old[0],new[0]]+=1
                        if t<DEVELOP:
                            relation_seen[old[0],new[0]].add((old,new))
                        lower_proposals.append({"frame":t,"from":old,"to":new,**value})
            # A later coexistence contradicts the exclusive handoff assumption; release it without merging other tracks.
            for k in sorted(current):
                mate=handoff.active.get(k)
                if mate in current:
                    handoff.remove(k,t,"coexistence after exclusive handoff")
            if t==DEVELOP:
                relation_ready={k:len(v) for k,v in relation_seen.items() if len(v)>=Q["min_develop_distinct_handoffs"]}
            E={k:v for k,v in D.items() if any(r in relation_ready for r in ((k[0][0],k[1][0]),(k[1][0],k[0][0])))}
            # Directional handoffs cannot qualify the same-time shared-view premise.
            F={}
            scope=[len(row["C"]["observed"]) for row in rows]
            estimated=[len(row["C"]["estimated"]) for row in rows]
            direct=[len(row["direct"]) for row in rows]
            possible=set(D)|set(C)
            envelope=[sum(scope)-len(disjoint({x:1. for x in possible})),sum(scope)]
            uncertain=set(B)|set(C)|set(D)
            by_object=defaultdict(list)
            for ab in uncertain:
                for obj in ab:
                    by_object[obj].append(ab)
            obj_states={}
            for k in current:
                if len(by_object[k])>1:
                    state="CONFLICTED"
                elif k in link.active:
                    state="ASSOCIATED"
                elif by_object[k] or k in handoff.active:
                    state="MATCH_CANDIDATE"
                elif k not in multi or not quality[k]["good"]:
                    state="UNKNOWN"
                else:
                    state="LOCAL_ONLY"
                obj_states[k]=state
                state_counts[state]+=1
            row_count={m:sum(scope)-len(d) for m,d in zip(NAMES,({},B,C,D,E,F),strict=True)}
            if any(v<max(scope) for v in row_count.values()):
                raise ValueError("Identity counts violate a single-camera bound")
            if t%6==0:
                camera_top={}
                for ab, evidence in simultaneous.items():
                    camera_pair=ab[0][0],ab[1][0]
                    old=camera_top.get(camera_pair)
                    if old is None or evidence["appearance"]>old["scores"]["appearance"]:
                        camera_top[camera_pair]={"frame":t,"locals":ab,"scores":evidence,
                            "gates_passed":ab in B,"research_state":"MATCH_CANDIDATE" if ab in B else "UNKNOWN"}
                diagnostics.extend(camera_top.values())
                for k,v in B.items():
                    p=simultaneous[k]
                    hist=repeated.get(k,{})
                    verified_candidate_frames.append({"frame":t,"locals":k,"scores":p,"multi":hist,
                       "method_C":k in C,"method_D":k in D,"method_E":k in E,"research_state":"ASSOCIATED" if k in D else "MATCH_CANDIDATE"})
            for name,sets in (("B",B),("C",C),("D",D),("E",E),("F",F)):
                connected[name]+=len(sets)
            put(writer,{"frame":t,"local_direct":direct,"local_confirmed":scope,"local_estimated":estimated,
                         "methods":row_count,"pair_envelope":envelope,"candidate_links":len(uncertain),
                         "track_status":[{"local":k,"state":state,"global_id":global_key(k,link.active.get(k)),
                             "handoff_id":global_key(k,handoff.active[k]) if k in handoff.active else None} for k,state in obj_states.items()],
                         "live_pairs":[[k[0],k[1],v] for k,v in D.items()]})
            summaries.append({"frame":t,"direct":direct,"confirmed":scope,"inferred":estimated,"counts":row_count,
                              "conditional_envelope":envelope,"unknown_link_count":len(uncertain)})
            latency.append((perf_counter()-ft)*1000)
            if t and t%600==0:
                print(f"Association {t}/2461 | {perf_counter()-start:.0f}s",flush=True)
    save(out/"summary-timeline.json",summaries)
    save(out/"simultaneous-candidates.json",verified_candidate_frames)
    save(out/"handoff-candidates.json",lower_proposals)
    save(out/"review-diagnostics.json",diagnostics)
    if diagnostics:
        top=np.quantile([row["scores"]["appearance"] for row in diagnostics],[.5,.95,1]).tolist()
    else:
        top=None
    save(out/"identity-ledger.json",{"simultaneous":link.journal,"temporal":handoff.journal})
    save(out/"metrics.json",{"elapsed_seconds":perf_counter()-start,"latency_ms_p50_p95_p99":np.quantile(latency,[.5,.95,.99]).tolist(),
        "state_rows":state_counts,"count_adjustments_object_rows":connected,"frame_count":len(summaries),
        "development_directed_pairs":{f"{x}->{y}":len(v) for (x,y),v in relation_seen.items()},
        "qualified_development_handoff_directions":{f"{x}->{y}":v for (x,y),v in relation_ready.items()},
        "diagnostic_pair_frame_rows":len(diagnostics),"diagnostic_top_pair_cosine_p50_p95_max":top,"full_handoff_candidates":len(lower_proposals),"temporal_rollbacks":sum(x["status"]=="UNKNOWN" for x in handoff.journal),
        "simultaneous_rollbacks":sum(x["status"]=="UNKNOWN" for x in link.journal),"same_camera_component_conflicts":0,
        "association_types":"simultaneous candidates and temporal handoffs recorded separately",
        "F_gate":"Verified shared field and validated capture offset unavailable. No operational merge."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("r83","features","out"):
        p.add_argument(k,type=Path)
    field(p.parse_args())
